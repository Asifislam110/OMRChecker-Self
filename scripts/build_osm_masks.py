"""Offline compiler. Accept only the exact archived TEST_ONLY blank PDF bytes."""
import base64
import hashlib
import json
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.reliable_omr.booklet.geometry import load_geometry
from src.reliable_omr.booklet.measurement import BLANKS, GEOMETRY_SHA, binding, windows
from src.reliable_omr.booklet.reader import BookletPageReader
from src.reliable_omr.imaging import iter_pdf_pages

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "artifacts/osm/phase-2b/generated"
MANIFEST_SHA = "b9c27962caae5bb4a1cf91ee8d3e0409c12f244e9a66f2702f349e10ad1a97ae"


def verified(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("untrusted_blank_artwork")
    return data


def issuance(serial):
    data = verified(ARCHIVE / "issuance-manifest.json", MANIFEST_SHA)
    return next(b for b in json.loads(data)["booklets"] if b["bookletSerial"] == serial)


def compile_pack(code):
    serial, digest = BLANKS[code]
    issued = issuance(serial)
    art = load_geometry(code, expected_revision=issued["geometryRevision"])
    if hashlib.sha256(art._source).hexdigest() != GEOMETRY_SHA:
        raise ValueError("geometry_digest_mismatch")
    pdf = verified(ARCHIVE / f"TEST_ONLY_{code}_{serial}.pdf", digest)
    reader = BookletPageReader()
    pages = {}
    for n, image in enumerate(iter_pdf_pages(pdf, art.layout["page"]["canonicalDpi"],
                                            issued["expectedPageCount"], 60_000_000), 1):
        if not art.page_fields(n):
            continue
        frame = reader.read_registered_page(image)
        frame.verify(art, issued)
        if frame.read.identity.page_number != n:
            raise ValueError("unexpected_blank_page")
        masks = pages[str(n)] = {}
        for (field, label), w, _ in windows(art, art.to_page_template(n)):
            crop = frame.canonical[w.roi]
            printed = cv2.dilate((crop < 128).astype(np.uint8), np.ones((3, 3), np.uint8))
            excluded = (printed > 0) & w.interior
            if not excluded.any():
                raise ValueError(f"Missing label {field}/{label}")
            masks.setdefault(field, {})[label] = [
                base64.b64encode(buf).decode("ascii")
                for buf in (np.packbits(excluded), crop[excluded])
            ]
    if set(pages) != {str(f["page"]) for f in art.layout["fields"]}:
        raise ValueError("missing_blank_page")
    data = json.dumps(dict(binding=binding(art), pages=pages), sort_keys=True, separators=(",", ":"))
    return zlib.compress(data.encode(), 9)


if __name__ == "__main__":
    cv2.setNumThreads(2)
    target = Path(sys.argv[1])
    target.mkdir(exist_ok=True, parents=True)
    for code in BLANKS:
        data = compile_pack(code)
        print(code, hashlib.sha256(data).hexdigest(), flush=True)
        with (target / (code + ".mask")).open("xb") as stream:
            stream.write(data)


