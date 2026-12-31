"""Decode uploaded bytes into page images.

Shared by workflows that need rasterised pages. The school recognizer still
uses its own ``_decode_pdf``; moving it onto this function is a Phase 2A step
that needs baseline parity first.
"""

from typing import Iterator, List, Tuple

import numpy as np

from src.reliable_omr.opencv import require_cv2


class ImageDecodeError(ValueError):
    """Raised when bytes are not a readable image or PDF within the limits."""


def decode_pages(
    data: bytes,
    dpi: float,
    max_pages: int,
    max_pixels_per_page: int = 60_000_000,
) -> Tuple[str, List[np.ndarray]]:
    """Return ``(source_type, grayscale pages)`` for image or PDF bytes."""

    if not data:
        raise ImageDecodeError("Uploaded file is empty")
    if data[:5] == b"%PDF-":
        return "pdf", list(iter_pdf_pages(data, dpi, max_pages, max_pixels_per_page))
    cv2 = require_cv2()
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ImageDecodeError("Input is neither a supported image nor a valid PDF")
    if image.shape[0] * image.shape[1] > max_pixels_per_page:
        raise ImageDecodeError("Image exceeds the page pixel limit")
    return "image", [image]


def iter_pdf_pages(
    data: bytes, dpi: float, max_pages: int, max_pixels_per_page: int
) -> Iterator[np.ndarray]:
    try:
        import pymupdf as fitz
    except ImportError:  # pragma: no cover - older PyMuPDF exposes ``fitz``
        try:
            import fitz  # type: ignore[no-redef]
        except ImportError as exc:
            raise ImageDecodeError("PyMuPDF is required to process PDF input") from exc
    try:
        document = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ImageDecodeError("Could not open PDF: {}".format(exc)) from exc
    try:
        if len(document) == 0:
            raise ImageDecodeError("PDF contains no pages")
        if len(document) > max_pages:
            raise ImageDecodeError(
                "PDF contains {} pages; maximum is {}".format(len(document), max_pages)
            )
        scale = dpi / 72.0
        if document.needs_pass:
            raise ImageDecodeError("Protected PDFs are not supported")
        for page in document:
            if page.rect.width * page.rect.height * scale * scale > max_pixels_per_page:
                raise ImageDecodeError("PDF page exceeds the page pixel limit")
            pixmap = page.get_pixmap(
                matrix=fitz.Matrix(scale, scale), colorspace=fitz.csGRAY, alpha=False
            )
            yield np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
                pixmap.height, pixmap.width
            )
    except ImageDecodeError:
        raise
    except Exception as exc:
        raise ImageDecodeError("Could not render PDF page") from exc
    finally:
        document.close()
