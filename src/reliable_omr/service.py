"""FastAPI boundary for the reliable OMR library.

Run with:
    uvicorn src.reliable_omr.service:app --host 0.0.0.0 --port 8000
"""

import hashlib
import json
from starlette.concurrency import run_in_threadpool
import os
import secrets
from threading import Lock
from pathlib import Path
from typing import Any, Optional, Union

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile

from src.reliable_omr.calibration import CalibratorError, SerializedRiskCalibrator
from src.reliable_omr.definition import SheetDefinitionError
from src.reliable_omr.opencv import cv2, has_aruco
from src.reliable_omr.recognizer import (
    PROCESSOR_VERSION,
    RecognitionInputError,
    ReliableOMRRecognizer,
)


DEFAULT_MAX_UPLOAD_BYTES = 30 * 1024 * 1024


def _load_configured_calibrator(
    source: Optional[Union[str, Path, SerializedRiskCalibrator]]
) -> Optional[SerializedRiskCalibrator]:
    if isinstance(source, SerializedRiskCalibrator):
        return source
    configured = source or os.getenv("OMR_CALIBRATOR_PATH")
    if not configured:
        return None
    return SerializedRiskCalibrator.load(configured)


def check_pdf_budget(data, definition):
    # The existing OMR recognizer materializes the complete grayscale page list.
    if not data.startswith(b"%PDF-"):
        return
    import pymupdf
    pymupdf.TOOLS.mupdf_display_errors(False)
    pymupdf.TOOLS.mupdf_display_warnings(False)
    try:
        with pymupdf.open(stream=data,filetype="pdf") as doc:
            scale = float(definition["page"]["canonical_dpi"])/72
            if not 1 <= len(doc) <= 50 or not 0 < scale <= 20:
                raise ValueError()
            total = 0
            for page in doc:
                w,h = page.rect.width * scale, page.rect.height * scale
                total += w*h
                if not (0 < w <= 16000 and 0 < h <= 16000 and w*h <= 60_000_000 and total <= 450_000_000):
                    raise ValueError()
    except Exception as exc:
        raise HTTPException(422,"invalid PDF or document limit exceeded") from exc


def create_app(
    calibrator: Optional[
        Union[str, Path, SerializedRiskCalibrator]
    ] = None,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    include_rectified_image: bool = True,
    api_key: Optional[str] = None,
) -> FastAPI:
    configured_api_key = (
        api_key if api_key is not None else os.getenv("OMR_API_KEY")
    )
    if configured_api_key is not None and not configured_api_key.strip():
        configured_api_key = None
    app = FastAPI(
        title="Reliable OMR Service",
        version=PROCESSOR_VERSION,
        description=(
            "Classical OpenCV OMR with versioned geometry, explicit quality "
            "gates, and review-first confidence routing."
        ),
    )
    try:
        configured_calibrator = _load_configured_calibrator(calibrator)
        calibrator_error = None
    except (OSError, ValueError, CalibratorError) as exc:
        configured_calibrator = None
        calibrator_error = "configured calibration invalid"

    @app.get("/health")
    async def health() -> Any:
        capabilities = {
            "opencv": cv2 is not None,
            "aruco": has_aruco(),
            "pdf": _module_available("pymupdf") or _module_available("fitz"),
            "calibrator_loaded": configured_calibrator is not None,
            "api_key_required": configured_api_key is not None,
        }
        errors = []
        if cv2 is None:
            errors.append("opencv_unavailable")
        elif not has_aruco():
            errors.append("aruco_unavailable")
        if calibrator_error:
            errors.append("calibrator_invalid")
        return {
            "status": "ok" if not errors else "degraded",
            "service_version": PROCESSOR_VERSION,
            "capabilities": capabilities,
            "errors": errors,
            "calibrator_error": calibrator_error,
        }

    @app.post("/process")
    async def process(
        file: UploadFile = File(...),
        sheet_definition: str = Form(...),
        capture_mode: str = Form("scanner"),
        x_api_key: Optional[str] = Header(None, alias="X-Api-Key"),
    ) -> Any:
        if configured_api_key is not None and not secrets.compare_digest(
            x_api_key or "", configured_api_key
        ):
            raise HTTPException(
                status_code=401,
                detail="invalid or missing API key",
                headers={"WWW-Authenticate": "ApiKey"},
            )
        content_type = (file.content_type or "").lower()
        if content_type and not (
            content_type.startswith("image/")
            or content_type
            in {"application/pdf", "application/octet-stream"}
        ):
            raise HTTPException(
                status_code=415,
                detail="file must be an image or PDF",
            )
        data = await file.read(max_upload_bytes + 1)
        if len(data) > max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail="file exceeds the {} byte limit".format(
                    max_upload_bytes
                ),
            )
        if len(sheet_definition) > 512_000:
            raise HTTPException(413, "definition too large")
        try:
            definition = json.loads(sheet_definition)
            if not isinstance(definition, dict):
                raise ValueError()
        except (ValueError, RecursionError):
            raise HTTPException(422, "expected a JSON definition")
        try:
            recognizer = ReliableOMRRecognizer(
                sheet_definition=definition,
                calibrator=configured_calibrator,
                include_rectified_image=include_rectified_image,
            )
            await run_in_threadpool(check_pdf_budget, data, definition)
            return (await run_in_threadpool(recognizer.recognize, data, capture_mode=capture_mode)).to_dict()
        except SheetDefinitionError as exc:
            raise HTTPException(status_code=422, detail="invalid scan or processing configuration") from exc
        except RecognitionInputError as exc:
            raise HTTPException(status_code=422, detail="invalid scan or processing configuration") from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail="invalid scan or processing configuration") from exc

    # Separate opt-in from the school A4 endpoint. Never allow anonymous reads.
    reader_key = os.getenv("OSM_READER_API_KEY", "").strip()
    if reader_key:
        document_lock = Lock()

        @app.post("/osm/read")
        def read_booklet(
            file: UploadFile = File(...),
            x_api_key: Optional[str] = Header(None, alias="X-Api-Key"),
        ) -> Any:
            if not secrets.compare_digest((x_api_key or "").encode(), reader_key.encode()):
                raise HTTPException(status_code=401, detail="invalid or missing API key")
            limit = 200 * 1024 * 1024
            with document_lock:
                return process_booklet(file, limit)

        def process_booklet(file: UploadFile, limit: int) -> Any:
            from src.reliable_omr.booklet import BookletPageReader
            from src.reliable_omr.imaging import ImageDecodeError

            data = file.file.read(limit + 1)
            if len(data) > limit:
                raise HTTPException(status_code=413, detail="scan exceeds the byte limit")
            if not data.startswith((b"%PDF-", bytes.fromhex("89504e470d0a1a0a"), bytes.fromhex("ffd8ff"))):
                raise HTTPException(status_code=415, detail="expected PDF, PNG or JPEG")
            try:
                pages = BookletPageReader().read_document(data)
            except ImageDecodeError as exc:
                raise HTTPException(status_code=422, detail="invalid scan or page limit exceeded") from exc
            except RuntimeError as exc:
                raise HTTPException(status_code=503, detail="booklet reader unavailable") from exc
            return {
                "sha256": hashlib.sha256(data).hexdigest(),
                "page_count": len(pages),
                "pages": [page.to_dict() for page in pages],
            }

    return app


def _module_available(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


app = create_app()
