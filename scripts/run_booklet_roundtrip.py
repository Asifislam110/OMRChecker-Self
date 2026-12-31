"""Generate-then-read proof for answer-booklet identity (OSM Phase 1A).

Reads booklets printed by the E-Sheet renderer and compares what the reader
observed with what the issuance manifest says was printed. The reader never
sees the manifest or the page order; expected values are only used afterwards
to score it.

    python scripts/run_booklet_roundtrip.py --generated <dir> --out <dir> \
        [--reference <sample.pdf> ...]

Outputs per-page evidence (JSON, CSV), overlays and summary.json. Every
accepted page is scored correct or wrong; a wrong acceptance is a silent error.
"""

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reliable_omr.booklet import BookletPageReader, PageReadStatus  # noqa: E402
from src.reliable_omr.booklet.assembly import assemble_batch  # noqa: E402
from src.reliable_omr.booklet.contracts import BookletPageRead  # noqa: E402
from src.reliable_omr.booklet.layout import Region  # noqa: E402
from src.reliable_omr.booklet.registration import Registration, rectify  # noqa: E402
from src.reliable_omr.booklet.registry import BookletRegistry, ScanContext  # noqa: E402
from src.reliable_omr.opencv import require_cv2  # noqa: E402

cv2 = require_cv2()
TEST_BATCH = ScanContext(allow_test_only=True)
# Page roles and both sides of each layout: cover, not-for-use, objective,
# short answers, long answers and rough work.
SAMPLE_PAGES = {
    "BISE-SGD-MATRIC-MATH-34": (1, 2, 3, 4, 5, 8, 15, 16, 17, 32, 34),
    "BISE-SGD-MATRIC-SCIENCE-26": (1, 2, 3, 5, 13, 14, 15, 26),
}


@dataclass(frozen=True)
class Truth:
    """What the manifest says is printed on one page of one file."""

    file: str
    serial: str
    template: str
    page: int
    page_qr: str
    page_token: str
    booklet_qr: str

    @property
    def label(self) -> str:
        return "{:02d}".format(self.page)

    @property
    def key(self) -> Tuple[str, int]:
        return (self.serial, self.page)


class Booklets:
    """The generated PDFs and their manifest truth."""

    def __init__(self, directory: Path, dpi: float):
        self.manifest = json.loads((directory / "issuance-manifest.json").read_text("utf-8"))
        report = json.loads((directory / "render-report.json").read_text("utf-8"))
        self._dpi = dpi
        self._paths = {b["bookletSerial"]: directory / b["file"] for b in report["booklets"]}
        self.truths: List[Truth] = []
        for booklet in self.manifest["booklets"]:
            for page in booklet["pages"]:
                self.truths.append(
                    Truth(
                        file=self._paths[booklet["bookletSerial"]].name,
                        serial=booklet["bookletSerial"],
                        template=booklet["templateCode"],
                        page=page["pageNumber"],
                        page_qr=page["pageQrPayload"],
                        page_token=page["pageToken"],
                        booklet_qr=booklet["bookletQrPayload"],
                    )
                )
        self.by_key = {truth.key: truth for truth in self.truths}

    def serials(self, template: Optional[str] = None) -> List[str]:
        return [
            b["bookletSerial"]
            for b in self.manifest["booklets"]
            if template is None or b["templateCode"] == template
        ]

    def image(self, serial: str, page: int) -> np.ndarray:
        return render_pdf_page(self._paths[serial], page - 1, self._dpi)


def render_pdf_page(path: Path, index: int, dpi: float) -> np.ndarray:
    import pymupdf

    with pymupdf.open(path) as document:
        pixmap = document[index].get_pixmap(
            matrix=pymupdf.Matrix(dpi / 72.0, dpi / 72.0), colorspace=pymupdf.csGRAY, alpha=False
        )
        return np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width).copy()


def pdf_page_count(path: Path) -> int:
    import pymupdf

    with pymupdf.open(path) as document:
        return len(document)


def error_codes(read: BookletPageRead) -> List[str]:
    return sorted({"{}:{}".format(r.code, r.scope) for r in read.reasons if r.severity == "error"})


def score(read: BookletPageRead, truth: Truth, rotation: int = 0) -> str:
    """correct, wrong (a silent error) or hold."""

    if read.status != PageReadStatus.READ or read.identity is None:
        return "hold"
    right = (
        read.identity.booklet_serial == truth.serial
        and read.identity.page_number == truth.page
        and read.identity.page_token == truth.page_token
        and read.registration.rotation_degrees == rotation
    )
    return "correct" if right else "wrong"


# --- clean read ------------------------------------------------------------


def run_clean(reader: BookletPageReader, booklets: Booklets, out: Path):
    reads: Dict[Tuple[str, int], BookletPageRead] = {}
    digests: Dict[Tuple[str, int], str] = {}
    evidence, rows = [], []
    tally = Counter()
    for truth in booklets.truths:
        image = booklets.image(truth.serial, truth.page)
        read = reader.read_page(image, truth.page - 1)
        reads[truth.key], digests[truth.key] = read, hashlib.sha256(image.tobytes()).hexdigest()
        expected_symbols = {
            "page_qr": truth.page_qr, "page_token": truth.page_token, "booklet_qr": truth.booklet_qr,
        }
        expected_labels = {"page_label": truth.label, "booklet_label": truth.serial}
        for symbol in read.symbols:
            tally["symbols"] += 1
            outcome = "unread" if not symbol.decoded else (
                "correct" if symbol.text == expected_symbols[symbol.role] else "wrong")
            tally["symbol_" + outcome] += 1
            tally["symbol_attempt_{}".format(symbol.attempt)] += 1
        for label in read.labels:
            tally["labels"] += 1
            outcome = "unread" if not label.read else (
                "correct" if label.text == expected_labels[label.role] else "wrong")
            tally["label_" + outcome] += 1
        if truth.page == reader.layout.cover_page:
            tally["cover_qr"] += 1
            cover = next((s for s in read.extra_symbols if s.role == "cover_qr"), None)
            outcome = "unread" if cover is None or not cover.decoded else (
                "correct" if cover.text == truth.booklet_qr else "wrong")
            tally["cover_qr_" + outcome] += 1
        tally["crosses_found"] += len(read.registration.cross_centres_px)
        tally["pages"] += 1
        tally["page_" + score(read, truth)] += 1
        tally["registered"] += read.registration.method == "four_cross_homography"
        tally["side_hint_correct"] += read.registration.physical_side_hint == (
            "odd" if truth.page % 2 else "even")
        evidence.append({"file": truth.file, "expected": truth.__dict__, "observed": read.to_dict()})
        rows.append(clean_row(read, truth))
    (out / "page-reads.json").write_text(json.dumps(evidence, indent=1), "utf-8")
    write_csv(out / "page-reads.csv", rows)
    observed_tokens = {r.identity.page_token for r in reads.values() if r.identity}
    errors = [s.centre_error_pt for r in reads.values() for s in r.symbols if s.centre_error_pt is not None]
    scores = [v for r in reads.values() for v in r.registration.cross_scores.values()]
    glyphs = [(min(l.glyph_scores), min(l.glyph_margins)) for r in reads.values() for l in r.labels if l.glyph_scores]
    times = [r.processing_ms for r in reads.values()]
    summary = dict(tally)
    summary.update(
        unique_page_tokens_read=len(observed_tokens),
        unique_page_tokens_expected=len({t.page_token for t in booklets.truths}),
        max_landmark_error_pt=max(errors, default=None),
        min_cross_score=min(scores, default=None),
        min_label_glyph_score=min((g[0] for g in glyphs), default=None),
        min_label_glyph_margin=min((g[1] for g in glyphs), default=None),
        mean_ms_per_page=round(sum(times) / len(times), 1),
        max_ms_per_page=max(times),
    )
    return reads, digests, summary


def clean_row(read: BookletPageRead, truth: Truth) -> Dict[str, object]:
    row: Dict[str, object] = {
        "file": truth.file, "source_index": read.source_index,
        "expected_serial": truth.serial, "expected_page": truth.label,
        "status": read.status.value, "outcome": score(read, truth),
        "rotation": read.registration.rotation_degrees, "side": read.side,
        "side_hint": read.registration.physical_side_hint,
    }
    for symbol in read.symbols:
        row[symbol.role] = symbol.text
        row[symbol.role + "_symbology"] = symbol.symbology
        row[symbol.role + "_attempt"] = symbol.attempt
        row[symbol.role + "_error_pt"] = symbol.centre_error_pt
    for label in read.labels:
        row[label.role] = label.text
        row[label.role + "_min_score"] = min(label.glyph_scores, default=None)
        row[label.role + "_min_margin"] = min(label.glyph_margins, default=None)
    for symbol in read.extra_symbols:
        row[symbol.role] = symbol.text
        row[symbol.role + "_attempt"] = symbol.attempt
        row[symbol.role + "_error_pt"] = symbol.centre_error_pt
    row["min_cross_score"] = min(read.registration.cross_scores.values(), default=None)
    row["reasons"] = " ".join(error_codes(read))
    row["ms"] = read.processing_ms
    return row


# --- assembly scenarios ----------------------------------------------------


def run_assembly(booklets: Booklets, reads, digests, seed: int) -> List[Dict[str, object]]:
    registry = BookletRegistry.from_manifest(booklets.manifest)
    rng = random.Random(seed)
    results = []

    def batch(keys: Sequence[Tuple[str, int]]):
        """Reads re-indexed as one upload, with their image digests."""
        pages = [replace(reads[key], source_index=index) for index, key in enumerate(keys)]
        return pages, [digests[key] for key in keys]

    def keys_of(serial: str) -> List[Tuple[str, int]]:
        return [t.key for t in booklets.truths if t.serial == serial]

    def record(name, keys, expected_status, expected_codes, registry_=registry, context=TEST_BATCH):
        pages, hashes = batch(keys)
        result = assemble_batch(pages, registry_, context, hashes)
        codes = sorted(
            {r.code for r in result.reasons if r.severity == "error"}
            | {r.code for b in result.booklets for r in b.reasons}
            | {r.code for p in result.held_pages for r in p.reasons}
        )
        # Every placed page must be the page its own manifest entry says it is.
        placed_right = all(
            keys[source] == (b.booklet_serial, number)
            for b in result.booklets for number, source in b.page_sources.items()
        )
        results.append({
            "scenario": name, "pages": len(keys),
            "expected_status": expected_status, "status": result.status.value,
            "expected_codes": sorted(expected_codes), "codes": codes,
            "notices": sorted(r.code for r in result.reasons if r.severity != "error"),
            "booklets": [
                {"serial": b.booklet_serial, "status": b.status.value, "placed": len(b.page_sources),
                 "missing": b.missing_pages, "duplicates": {str(k): v for k, v in b.duplicate_pages.items()}}
                for b in result.booklets
            ],
            "held_pages": len(result.held_pages),
            "pages_placed_correctly": placed_right,
            "passed": result.status.value == expected_status and codes == sorted(expected_codes) and placed_right,
        })

    serials = booklets.serials()
    for serial in serials:
        record("complete booklet {} in order".format(serial), keys_of(serial), "complete", [])
    for serial in serials:
        shuffled = keys_of(serial)
        rng.shuffle(shuffled)
        record("shuffled booklet {}".format(serial), shuffled, "complete", [])
    first, second = serials[0], serials[1]
    other_template = next(s for s in serials if booklets.by_key[(s, 1)].template != booklets.by_key[(first, 1)].template)
    record("reversed booklet", keys_of(first)[::-1], "complete", [])
    record("one page missing", [k for k in keys_of(first) if k[1] != 7], "hold", ["missing_pages"])
    record("last three pages missing", keys_of(first)[:-3], "hold", ["missing_pages"])
    record("one page scanned twice", keys_of(first) + [(first, 12)], "hold", ["duplicate_page"])
    record("two booklets in one upload, not allowed", keys_of(first) + keys_of(second), "hold", ["mixed_booklets"])
    allowed = replace(TEST_BATCH, allow_multiple_booklets=True)
    mixed = keys_of(first) + keys_of(second) + keys_of(other_template)
    rng.shuffle(mixed)
    record("three booklets shuffled together, allowed", mixed, "complete", [], context=allowed)
    record("stray page of another booklet", keys_of(first) + [(second, 9)], "hold",
           ["missing_pages", "mixed_booklets"])
    record("all four booklets, allowed", [t.key for t in booklets.truths], "complete", [], context=allowed)

    def registry_with(change: Callable[[dict], None]) -> BookletRegistry:
        data = json.loads(json.dumps(booklets.manifest))
        change(data)
        return BookletRegistry.from_manifest(data)

    def set_status(data, status):
        data["booklets"][0]["status"] = status

    record("booklet never issued", keys_of(first), "hold", ["unknown_booklet", "unresolved_pages"],
           registry_=registry_with(lambda d: d["booklets"].pop(0)))
    record("booklet revoked", keys_of(first), "hold", ["booklet_not_usable", "unresolved_pages"],
           registry_=registry_with(lambda d: set_status(d, "revoked")))
    record("booklet void", keys_of(first), "hold", ["booklet_not_usable", "unresolved_pages"],
           registry_=registry_with(lambda d: set_status(d, "void")))
    record("wrong template for the batch", keys_of(first), "hold", ["wrong_template", "unresolved_pages"],
           context=replace(TEST_BATCH, template_code=booklets.by_key[(other_template, 1)].template))
    record("wrong exam for the batch", keys_of(first), "hold", ["wrong_exam", "unresolved_pages"],
           context=replace(TEST_BATCH, exam_code="EXAM-OTHER"))
    record("test booklet in a live batch", keys_of(first), "hold", ["test_only_booklet", "unresolved_pages"],
           context=ScanContext())
    return results


# --- transformed scans -----------------------------------------------------


def _affine(image, matrix):
    return cv2.warpAffine(image, matrix, (image.shape[1], image.shape[0]), borderValue=255)


def _skew(degrees, shift=(0.0, 0.0), scale=1.0):
    def apply(image):
        matrix = cv2.getRotationMatrix2D((image.shape[1] / 2, image.shape[0] / 2), degrees, scale)
        matrix[:, 2] += shift
        return _affine(image, matrix)
    return apply


def _turn(quarter_turns, then=None):
    def apply(image):
        turned = np.ascontiguousarray(np.rot90(image, k=-quarter_turns))
        return then(turned) if then else turned
    return apply


def _resample(factor):
    return lambda image: cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)


def _noisy(image):
    blurred = cv2.GaussianBlur(image, (0, 0), 1.5).astype(np.float32)
    noise = np.random.default_rng(7).normal(0.0, 8.0, image.shape)
    return np.clip(blurred + noise, 0, 255).astype(np.uint8)


def _jpeg(quality):
    def apply(image):
        _, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    return apply


def _faded(image):
    return (255 - (255 - image.astype(np.float32)) * 0.45).astype(np.uint8)


def _crop_left(points):
    return lambda image: np.ascontiguousarray(image[:, int(points * image.shape[0] / 841.89):])


# name, transform, clockwise rotation the reader must report
TRANSFORMS: Tuple[Tuple[str, Callable[[np.ndarray], np.ndarray], int], ...] = (
    ("rotate_90", _turn(1), 90),
    ("rotate_180", _turn(2), 180),
    ("rotate_270", _turn(3), 270),
    ("skew_+1deg", _skew(1.0), 0),
    ("skew_-1deg", _skew(-1.0), 0),
    ("skew_+3deg", _skew(3.0), 0),
    ("skew_-3deg", _skew(-3.0), 0),
    ("shift_40_-30px", _skew(0.0, (40.0, -30.0)), 0),
    ("scale_96pct", _skew(0.0, scale=0.96), 0),
    ("scale_103pct", _skew(0.0, scale=1.03), 0),
    ("rotate_180_skew_2deg", _turn(2, _skew(2.0)), 180),
    ("rotate_90_skew_-2deg_shift", _turn(1, _skew(-2.0, (-25.0, 20.0))), 90),
    ("scan_200dpi", _resample(200.0 / 300.0), 0),
    ("scan_150dpi", _resample(0.5), 0),
    ("blur_and_noise", _noisy, 0),
    ("jpeg_quality_35", _jpeg(35), 0),
    ("faded_print", _faded, 0),
    ("crop_left_45pt", _crop_left(45.0), 0),
)


def sample_keys(booklets: Booklets) -> List[Tuple[str, int]]:
    keys = []
    for template, pages in SAMPLE_PAGES.items():
        first, second = booklets.serials(template)[:2]
        keys += [(first, page) for page in pages]
        keys += [(second, page) for page in pages[2:6:3]]
    return keys


def run_transforms(reader: BookletPageReader, booklets: Booklets, out: Path):
    rows, samples = [], {}
    for key in sample_keys(booklets):
        truth, image = booklets.by_key[key], booklets.image(*key)
        for name, transform, rotation in TRANSFORMS:
            changed = transform(image)
            read = reader.read_page(changed)
            outcome = score(read, truth, rotation)
            rows.append({
                "transform": name, "template": truth.template, "serial": truth.serial,
                "expected_page": truth.label, "side": "odd" if truth.page % 2 else "even",
                "expected_rotation": rotation, "rotation": read.registration.rotation_degrees,
                "status": read.status.value, "outcome": outcome,
                "read_serial": read.identity.booklet_serial if read.identity else None,
                "read_page": read.identity.page_number if read.identity else None,
                "attempts": " ".join(str(s.attempt) for s in read.symbols),
                "reasons": " ".join(error_codes(read)), "ms": read.processing_ms,
            })
            samples.setdefault((name, outcome), (changed, read, truth))
    write_csv(out / "transform-reads.csv", rows)
    table = {}
    for row in rows:
        entry = table.setdefault(row["transform"], Counter())
        entry["pages"] += 1
        entry[row["outcome"]] += 1
        if row["outcome"] == "hold":
            entry["hold:" + row["reasons"]] += 1
    return {name: dict(counts) for name, counts in table.items()}, samples


# --- damaged and conflicting pages -------------------------------------------


def source_box(read: BookletPageRead, region: Region, margin: int) -> Tuple[int, int, int, int]:
    """Where a canonical region lies on the source image of an upright page."""

    inverse = np.linalg.inv(np.asarray(read.registration.transform))
    corners = np.asarray([
        [region.x - margin, region.y - margin, 1.0],
        [region.x + region.width + margin, region.y + region.height + margin, 1.0],
    ]) @ inverse.T
    (x0, y0), (x1, y1) = (corners[:, :2] / corners[:, 2:3]).round().astype(int)
    return x0, y0, x1, y1


def run_damage(reader: BookletPageReader, booklets: Booklets, reads, out: Path):
    layout = reader.layout
    regions = {r.role: r for r, _ in layout.symbol_regions()}
    regions.update({r.role: r for r, _ in layout.label_regions()})
    regions.update({r.role: r for r, _ in layout.cover_symbol_regions()})
    # The strip holding all three codes and both labels, between the crosses.
    top, left, right = (int(v * layout.px_per_pt) for v in (38.0, 62.0, 552.0))
    header = Region("header", left, top, right - left, layout.header_height_px() - top)
    rows, samples = [], {}

    def erase(image, read, role, margin=8):
        x0, y0, x1, y1 = source_box(read, regions[role], margin)
        image[y0:y1, x0:x1] = 255

    def transplant(image, read, role, donor_key, margin=0):
        region = header if role == "header" else regions[role]
        x0, y0, x1, y1 = source_box(read, region, margin)
        dx0, dy0, _, _ = source_box(reads[donor_key], region, margin)
        donor = booklets.image(*donor_key)
        image[y0:y1, x0:x1] = donor[dy0 : dy0 + (y1 - y0), dx0 : dx0 + (x1 - x0)]

    def smudge(image, read, role, fraction):
        x0, y0, x1, y1 = source_box(read, regions[role], 0)
        width = int((x1 - x0) * fraction)
        left = x0 + (x1 - x0 - width) // 2
        image[y0:y1, left : left + width] = 0

    def erase_cross(image, read, corner):
        x, y = (int(round(v)) for v in read.registration.cross_centres_px[corner])
        image[max(0, y - 60) : y + 60, max(0, x - 60) : x + 60] = 255

    for template, pages in SAMPLE_PAGES.items():
        first, second = booklets.serials(template)[:2]
        for page in pages[:6]:
            key, truth = (first, page), booklets.by_key[(first, page)]
            read = reads[key]
            neighbour = (first, page + 2)       # same side, same booklet
            stranger = (second, page)           # same side, other booklet
            cases = [
                ("erase_" + role, lambda im, role=role: erase(im, read, role), {"hold"}, "symbol_missing:" + role)
                for role in ("page_qr", "page_token", "booklet_qr")
            ] + [
                ("erase_" + role, lambda im, role=role: erase(im, read, role, 0), {"hold"}, "label_unverified:" + role)
                for role in ("page_label", "booklet_label")
            ] + [
                ("erase_cross_" + corner, lambda im, corner=corner: erase_cross(im, read, corner), {"hold"}, "cross_missing:" + corner)
                for corner in ("top_left", "top_right", "bottom_right", "bottom_left")
            ] + [
                ("page_qr_of_another_page", lambda im: transplant(im, read, "page_qr", neighbour), {"hold"}, "code_conflict:page"),
                ("barcode_of_another_page", lambda im: transplant(im, read, "page_token", neighbour), {"hold"}, "code_conflict:page"),
                ("barcode_of_another_booklet", lambda im: transplant(im, read, "page_token", stranger), {"hold"}, "code_conflict:page"),
                ("booklet_qr_of_another_booklet", lambda im: transplant(im, read, "booklet_qr", stranger), {"hold"}, "code_conflict:page"),
                ("page_label_of_another_page", lambda im: transplant(im, read, "page_label", neighbour), {"hold"}, "label_mismatch:page_label"),
                ("booklet_label_of_another_booklet", lambda im: transplant(im, read, "booklet_label", stranger), {"hold"}, "label_mismatch:booklet_label"),
                # Partly covered codes may still decode through error correction;
                # they must never decode to something else.
                ("page_qr_25pct_covered", lambda im: smudge(im, read, "page_qr", 0.25), {"hold", "correct"}, None),
                ("barcode_15pct_covered", lambda im: smudge(im, read, "page_token", 0.15), {"hold", "correct"}, None),
                ("booklet_qr_25pct_covered", lambda im: smudge(im, read, "booklet_qr", 0.25), {"hold", "correct"}, None),
            ]
            if page == layout.cover_page:
                cases += [
                    ("erase_cover_qr", lambda im: erase(im, read, "cover_qr"), {"hold"}, "symbol_missing:cover_qr"),
                    ("cover_qr_of_another_booklet", lambda im: transplant(im, read, "cover_qr", stranger), {"hold"}, "code_conflict:cover_qr"),
                ]
            for name, damage, allowed, expected_reason in cases:
                image = booklets.image(*key)
                damage(image)
                result = reader.read_page(image)
                outcome, reasons = score(result, truth), error_codes(result)
                passed = outcome in allowed and (expected_reason is None or outcome != "hold" or expected_reason in reasons)
                rows.append({
                    "case": name, "template": template, "serial": first, "page": truth.label,
                    "allowed": "/".join(sorted(allowed)), "expected_reason": expected_reason,
                    "outcome": outcome, "reasons": " ".join(reasons), "passed": passed,
                })
                samples.setdefault(name, (image, result, truth))

            # A whole header copied from another page is a valid identity for
            # that page; it can only be caught when the real page also arrives.
            image = booklets.image(*key)
            transplant(image, read, "header", neighbour)
            copied = reader.read_page(image)
            donor_truth = booklets.by_key[neighbour]
            registry = BookletRegistry.from_manifest(booklets.manifest)
            upload = [replace(reads[t.key], source_index=i) for i, t in enumerate(x for x in booklets.truths if x.serial == first and x.page != page)]
            upload.append(replace(copied, source_index=len(upload)))
            assembled = assemble_batch(upload, registry, TEST_BATCH)
            codes = sorted({r.code for b in assembled.booklets for r in b.reasons})
            rows.append({
                "case": "whole_header_of_another_page", "template": template, "serial": first, "page": truth.label,
                "allowed": "reads as donor, then duplicate+missing at assembly", "expected_reason": "duplicate_page+missing_pages",
                "outcome": score(copied, donor_truth), "reasons": " ".join(codes),
                "passed": score(copied, donor_truth) == "correct" and assembled.status.value == "hold"
                and codes == ["duplicate_page", "missing_pages"],
            })
    write_csv(out / "damage-reads.csv", rows)
    table = {}
    for row in rows:
        entry = table.setdefault(row["case"], Counter())
        entry["pages"] += 1
        entry[row["outcome"]] += 1
        entry["passed"] += bool(row["passed"])
    return {name: dict(counts) for name, counts in table.items()}, samples


# --- static sample artwork ---------------------------------------------------


def run_reference(reader: BookletPageReader, booklets: Booklets, paths: Sequence[Path], out: Path):
    registry = BookletRegistry.from_manifest(booklets.manifest)
    rows, summary = [], {}
    for path in paths:
        counts = Counter()
        for index in range(pdf_page_count(path)):
            read = reader.read_page(render_pdf_page(path, index, reader.layout.dpi), index)
            accepted = read.identity is not None and not registry.check_page(read.identity, TEST_BATCH)
            counts["pages"] += 1
            counts["accepted" if accepted else "held"] += 1
            counts["registered_by_crosses"] += read.registration.method == "four_cross_homography"
            for code in error_codes(read):
                counts["reason:" + code] += 1
            rows.append({
                "file": path.name, "source_index": index, "status": read.status.value, "accepted": accepted,
                "rotation": read.registration.rotation_degrees,
                "codes_read": " ; ".join(str(s.text) for s in read.symbols),
                "labels_read": " ; ".join(str(l.text) for l in read.labels),
                "reasons": " ".join(error_codes(read)),
            })
        summary[path.name] = dict(counts)
    write_csv(out / "reference-sample-reads.csv", rows)
    return summary


# --- output ------------------------------------------------------------------


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    fields = list(dict.fromkeys(name for row in rows for name in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_overlay(path: Path, reader: BookletPageReader, image: np.ndarray, read: BookletPageRead, title: str) -> None:
    """The registered page with what was found marked on it, or the raw scan when it could not be registered."""

    layout, scale = reader.layout, 0.4
    green, red, blue = (0, 150, 0), (0, 0, 220), (200, 90, 0)
    if read.registration.transform is not None:
        registration = Registration(read.registration.rotation_degrees, np.asarray(read.registration.transform))
        canvas = cv2.cvtColor(rectify(image, registration, layout), cv2.COLOR_GRAY2BGR)
        for x, y in layout.cross_centres_px("odd"):
            cv2.circle(canvas, (int(round(x)), int(round(y))), 38, blue, 4)
        for symbol in read.symbols:
            x, y, w, h = symbol.region_px
            cv2.rectangle(canvas, (x, y), (x + w, y + h), green if symbol.decoded else red, 5)
            cv2.putText(canvas, str(symbol.text), (x - 60, y + h + 130), cv2.FONT_HERSHEY_SIMPLEX, 1.1, green if symbol.decoded else red, 3)
        for label in read.labels:
            x, y, w, h = label.region_px
            cv2.rectangle(canvas, (x, y), (x + w, y + h), green if label.read else red, 3)
    else:
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        for x, y in read.registration.cross_centres_px.values():
            cv2.circle(canvas, (int(round(x)), int(round(y))), 38, blue, 4)
    lines = [title, "status: {}  rotation: {}  identity: {}".format(
        read.status.value, read.registration.rotation_degrees,
        "{} p{:02d}".format(read.identity.booklet_serial, read.identity.page_number) if read.identity else "none",
    )] + ["hold: " + code for code in error_codes(read)]
    for index, line in enumerate(lines):
        origin = (340, canvas.shape[0] - 90 - 60 * (len(lines) - 1 - index))
        cv2.putText(canvas, line, origin, cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 12)
        cv2.putText(canvas, line, origin, cv2.FONT_HERSHEY_SIMPLEX, 1.3, red if index > 1 else (40, 40, 40), 3)
    small = cv2.resize(canvas, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 72])
    if ok:
        path.write_bytes(encoded.tobytes())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--generated", type=Path, required=True, help="Folder with the PDFs, issuance-manifest.json and render-report.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, nargs="*", default=[], help="Static sample PDFs that must not be accepted")
    parser.add_argument("--seed", type=int, default=20261229)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    overlays = args.out / "overlays"
    overlays.mkdir(exist_ok=True)

    reader = BookletPageReader()
    booklets = Booklets(args.generated, reader.layout.dpi)
    reads, digests, clean = run_clean(reader, booklets, args.out)
    assembly = run_assembly(booklets, reads, digests, args.seed)
    (args.out / "assembly-scenarios.json").write_text(json.dumps(assembly, indent=1), "utf-8")
    transforms, transform_samples = run_transforms(reader, booklets, args.out)
    damage, damage_samples = run_damage(reader, booklets, reads, args.out)
    reference = run_reference(reader, booklets, args.reference, args.out)

    for key in [(s, p) for s in booklets.serials() for p in (1, 2)][::3] + [(booklets.serials()[0], 3), (booklets.serials()[2], 26)]:
        truth = booklets.by_key[key]
        save_overlay(overlays / "clean_{}_p{:02d}.jpg".format(*key), reader, booklets.image(*key), reads[key], "clean {} p{}".format(truth.template, truth.label))
    for (name, outcome), (image, read, truth) in sorted(transform_samples.items()):
        if outcome != "correct" or name in ("rotate_90", "rotate_180_skew_2deg", "blur_and_noise", "skew_-3deg"):
            save_overlay(overlays / "transform_{}_{}.jpg".format(name, outcome), reader, image, read, "{} ({} p{})".format(name, truth.serial, truth.label))
    for name in ("erase_page_token", "erase_cross_bottom_right", "page_qr_of_another_page", "page_label_of_another_page", "booklet_qr_of_another_booklet", "barcode_15pct_covered"):
        image, read, truth = damage_samples[name]
        save_overlay(overlays / "damage_{}.jpg".format(name), reader, image, read, "{} ({} p{})".format(name, truth.serial, truth.label))

    transform_totals = Counter()
    for counts in transforms.values():
        for outcome in ("pages", "correct", "wrong", "hold"):
            transform_totals[outcome] += counts.get(outcome, 0)
    damage_totals = Counter()
    for counts in damage.values():
        for outcome in ("pages", "correct", "wrong", "hold", "passed"):
            damage_totals[outcome] += counts.get(outcome, 0)
    summary = {
        "layout": reader.layout.version_tag,
        "generated": str(args.generated),
        "clean": clean,
        "assembly": {"scenarios": len(assembly), "passed": sum(bool(s["passed"]) for s in assembly),
                     "failed": [s["scenario"] for s in assembly if not s["passed"]]},
        "transforms": {"totals": dict(transform_totals), "by_transform": transforms},
        "damage": {"totals": dict(damage_totals), "by_case": damage},
        "reference_samples": reference,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1), "utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
