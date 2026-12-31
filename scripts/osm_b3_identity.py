"""Offline TEST_ONLY spacing repair. No changes to the hosted booklet reader."""
from dataclasses import asdict, replace
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import sys

import cv2
import numpy as np
import pymupdf

from osm_b3_prints import OLD, OUT, manifest, pdf_path
from osm_reliability_fixtures import raster, inputs, setup
from src.reliable_omr.booklet.contracts import PageReadStatus
from src.reliable_omr.booklet.identity import resolve_page_identity
from src.reliable_omr.booklet.labels import read_label
from src.reliable_omr.booklet.reader import BookletPageReader
from src.reliable_omr.booklet.registered import RegisteredPage, fingerprint
from src.reliable_omr.booklet.registration import Registration

VERSION = "osm-test-glyph-spacing@2.3.0"


def spaced_label(gray, reader, original):
    """Use observed digit runs, never expected serials or code payloads, as origins."""
    region, count = next(r for r in reader.layout.label_regions() if r[0].role == original.role)
    x, y, w, h = region.as_list()
    crop = gray[y:y+h, x:x+w]
    cols = np.flatnonzero((crop < 150).sum(axis=0) >= 2)
    runs = np.split(cols, np.flatnonzero(np.diff(cols) > 1)+1)
    if len(runs) != count or not all(7 <= len(run) <= 20 for run in runs):
        return original
    centres = [int((run[0]+run[-1])//2) for run in runs]
    if centres[0] < 14 or centres[-1]+14 >= w or not all(16 <= d <= 25 for d in np.diff(centres)):
        return original
    digits = [read_label(gray, replace(region, x=x+c-14, width=29), 1,
                         reader._atlas, reader.layout) for c in centres]
    if not all(d.read for d in digits):
        return original
    return replace(original, read=True, text="".join(d.text for d in digits),
                   glyph_scores=[d.glyph_scores[0] for d in digits],
                   glyph_margins=[d.glyph_margins[0] for d in digits])


def read_test(reader, image, issued):
    if issued.get("testOnly") is not True or issued.get("status") != "issued":
        raise ValueError("test issuance required")
    frame = reader.read_registered_page(image)
    raw = frame.read
    if frame.canonical is None or {r.code for r in raw.reasons} != {"label_unverified"}:
        return frame, raw
    labels = [l if l.read else spaced_label(frame.canonical, reader, l) for l in raw.labels]
    identity, problems = resolve_page_identity(raw.symbols, labels)
    if not identity or problems:
        return frame, raw
    side = "odd" if identity.page_number % 2 else "even"
    reg = raw.registration
    if reg.physical_side_hint not in (None, side):
        return frame, raw
    extra = []
    if identity.page_number == reader.layout.cover_page:
        transform = Registration(reg.rotation_degrees, np.asarray(reg.transform))
        extra, problems = reader._read_cover(image, transform, identity, frame.canonical)
        if problems or not extra:
            return frame, raw
    result = replace(raw, status=PageReadStatus.READ, identity=identity, labels=labels,
                     extra_symbols=extra, reasons=[], side=side)
    return RegisteredPage._capture(image, result, frame.canonical), raw


def audit(args):
    b, historical, folder = args
    art, _, old = setup(b)
    file = old if historical else pdf_path(b)
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    reader = BookletPageReader()
    rows = []
    with pymupdf.open(file) as doc:
        assert len(doc) == len(b["pages"])
        for expected in b["pages"]:
            n = expected["pageNumber"]
            src = raster(doc, n)
            frame, original = read_test(reader, src, b)
            read = frame.read
            error = None
            try:
                residual = frame.verify(art, b)
                if residual > .5 or read.identity.page_number != n:
                    error = "wrong page or residual"
            except ValueError as exc:
                residual, error = None, str(exc)
            spans = [s for block in doc[n-1].get_text("rawdict", clip=pymupdf.Rect(430,90,580,110))["blocks"]
                     for line in block.get("lines", []) for s in line["spans"]]
            rows.append(dict(serial=b["bookletSerial"], page=n, template=b["templateCode"],
                             profile=VERSION, pdf=digest, source=frame.source_sha256,
                             canonical=frame.canonical_sha256, expected=expected,
                             observed=read.to_dict(), error=error, residualPx=residual,
                             oldLabels=[asdict(l) for l in original.labels],
                             oldReasons=[r.code for r in original.reasons],
                             header=fingerprint(src[375:435,1840:2300]),
                             origins=[dict(font=s["font"], size=s["size"],
                                           xy=[c["origin"] for c in s["chars"]]) for s in spans]))
    (folder/(b["bookletSerial"]+".json")).write_text(json.dumps(rows))
    print(file.stem, len(rows), "legacy holds", sum(bool(r["oldReasons"]) for r in rows),
          "failed", [r["page"] for r in rows if r["error"]], flush=True)
    return sum(bool(r["error"]) for r in rows)


if __name__ == "__main__":
    dev = sys.argv[1] == "pilot"
    folder = OUT/sys.argv[1]
    folder.mkdir()
    jobs = [(b, False, folder) for b in manifest()["booklets"]]
    if dev:
        jobs = [(inputs("development")[0], True, folder), jobs[0], jobs[12]]
    with ProcessPoolExecutor(max_workers=2) as pool:
        failures = sum(pool.map(audit, jobs))
    raise SystemExit(int(bool(failures)))
