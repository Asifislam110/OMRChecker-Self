"""Offline digital validation. Never submits scans, resolves users or persists marks."""

import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import psutil
import pymupdf
from compare_booklet_artwork import (
    INK_THRESHOLD,
    MATCH_FRACTION,
    TOLERANCE_PT,
    registered_ink,
)
from run_booklet_roundtrip import (
    BookletPageReader,
    Booklets,
    error_codes,
    render_pdf_page,
)

from src.reliable_omr.booklet.fields import Calibration, observe_fields
from src.reliable_omr.booklet.geometry import GeometryValidationError, load_geometry

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/osm/phase-2b"
PACKAGE = ROOT / "KeapLearnNew/docs/OSM_Copilot_Implementation_Package_v2"
SAMPLES = {
    34: (1, 2, 3, 4, 5, 8, 15, 16, 17, 31, 32, 33, 34),
    26: (1, 2, 3, 4, 5, 8, 13, 14, 15, 25, 26),
}
SCALE = 300 / 72


def peak_memory_mib():
    process = psutil.Process().memory_info()
    if hasattr(process, "peak_wset"):
        return round(process.peak_wset / 2**20, 2)
    import resource

    scale = 2**20 if sys.platform == "darwin" else 1024
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale, 2)


def metrics(values):
    if not values:
        return None
    return {
        k: round(float(v), 5)
        for k, v in zip(
            ("mean", "p95", "max"),
            (np.mean(values), np.percentile(values, 95), max(values)),
        )
    }


def measure(gray, artifact, n, exclusion_bank=None, capture=False):
    """Fit visible ring contours; a missing, deformed or distant outline is a hold."""
    details = []
    for field in artifact.page_fields(n):
        for opt in field["options"]:
            x, y = np.array(opt["centerPt"]) * SCALE - 0.5
            w, h = np.array([opt["widthPt"], opt["heightPt"]]) * SCALE
            edge = int(np.ceil(max(w, h) * 0.75))
            left, top = round(x) - edge, round(y) - edge
            roi = gray[top : top + 2 * edge + 1, left : left + 2 * edge + 1]
            candidates = []
            for contour in cv2.findContours(
                (roi < 180).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
            )[0]:
                if len(contour) < 12:
                    continue
                (cx, cy), (a, b), _ = cv2.fitEllipse(contour)
                if not (
                    0.80 * w < a < 1.2 * w
                    and 0.80 * h < b < 1.2 * h
                    and cv2.contourArea(contour) > 0.44 * w * h
                ):
                    continue
                centre = np.array([cx + left, cy + top])
                candidates.append((cv2.contourArea(contour), centre))
            item = {
                "field": field["fieldId"],
                "label": opt["label"],
                "referencePt": opt["centerPt"],
                "shape": opt["shape"],
            }
            if candidates:
                # Use the exterior contour, not whichever centre is closest to the expectation.
                _, centre = max(candidates, key=lambda c: c[0])
                err = float(np.linalg.norm(centre - [x, y])) / SCALE
                item.update(
                    measuredPt=((centre + 0.5) / SCALE).round(4).tolist(),
                    deviationPt=round(err, 5),
                    radiusFraction=round(err / opt["radiusPt"], 5),
                )
            # Retain at least the legacy 0.75 pt comparison precision and the
            # actual clearance between the inner mask and the nearest outline.
            clearance = 0.45 * opt["radiusPt"] - opt["strokePt"] / 2
            item["aligned"] = bool(candidates and err <= min(TOLERANCE_PT, clearance))
            yy, xx = np.ogrid[: roi.shape[0], : roi.shape[1]]
            radius = np.hypot(xx + left - x, yy + top - y) / (opt["radiusPt"] * SCALE)
            m = opt["measurement"]
            inner = radius <= m["inner"]
            bg = (radius >= m["backgroundInner"]) & (radius <= m["backgroundOuter"])
            item["clipped"] = (
                roi.shape != (2 * edge + 1, 2 * edge + 1)
                or not inner.any()
                or not bg.any()
            )
            item["printedInnerInkPx"] = int(np.sum((roi < INK_THRESHOLD) & inner))
            item["backgroundInkPx"] = int(np.sum((roi < INK_THRESHOLD) & bg))
            if exclusion_bank is not None:
                # Geometry experiment only. Freeze printed label stencils on the
                # first blank print; never derive an exclusion from the test page.
                key = (field["fieldId"], opt["label"])
                if capture:
                    printed = cv2.dilate(
                        (roi < INK_THRESHOLD).astype(np.uint8),
                        np.ones((3, 3), np.uint8),
                    )
                    exclusion_bank[key] = np.packbits((printed > 0) & inner)
                else:
                    labels = (
                        np.unpackbits(exclusion_bank[key], count=roi.size)
                        .reshape(roi.shape)
                        .astype(bool)
                    )
                    remaining = inner & ~labels
                    elliptical = np.hypot(
                        (xx + left - x) / (w / 2), (yy + top - y) / (h / 2)
                    )
                    outside = (elliptical >= m["backgroundInner"]) & (
                        elliptical <= m["backgroundOuter"]
                    )
                    item["blankStencilProbe"] = {
                        "retainedInnerPx": int(remaining.sum()),
                        "backgroundPx": int(outside.sum()),
                        "residualInnerInkPx": int(
                            np.sum((roi < INK_THRESHOLD) & remaining)
                        ),
                        "residualBackgroundInkPx": int(
                            np.sum((roi < INK_THRESHOLD) & outside)
                        ),
                    }
            details.append(item)
    return details


def compare(reference, canonical, layout):
    ref = registered_ink(reference, layout)
    gen = canonical < INK_THRESHOLD
    gen[: layout.header_height_px()] = False
    reach = round(TOLERANCE_PT * SCALE)
    kernel = np.ones((2 * reach + 1,) * 2, np.uint8)

    def recall(a, b):
        return round(
            float((a & cv2.dilate(b.astype(np.uint8), kernel).astype(bool)).sum())
            / max(1, int(a.sum())),
            5,
        )

    r, g = recall(ref, gen), recall(gen, ref)
    return {
        "referenceInkReproduced": r,
        "generatedInkInReference": g,
        "matches": min(r, g) >= MATCH_FRACTION,
    }


def variations(img):
    h, w = img.shape
    yield "rotation90", cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    for name, angle, scale, tx, ty in [
        ("skew", 1, 1, 0, 0),
        ("scale", 0, 0.97, 0, 0),
        ("translation", 0, 1, 8, -9),
    ]:
        mat = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
        mat[:, 2] += [tx, ty]
        yield name, cv2.warpAffine(img, mat, (w, h), borderValue=255)
    yield (
        "perspective",
        cv2.warpPerspective(
            img,
            np.array([[1.0, 0.002, 0], [0.001, 1.0, 0], [0.000001, -0.000001, 1.0]]),
            (w, h),
            borderValue=255,
        ),
    )
    yield (
        "margins",
        cv2.copyMakeBorder(img, 12, 12, 18, 18, cv2.BORDER_CONSTANT, value=255),
    )
    yield (
        "grayscale",
        cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), cv2.COLOR_BGR2GRAY),
    )
    yield "contrast", cv2.convertScaleAbs(img, alpha=0.82, beta=20)
    yield (
        "noise",
        np.clip(
            img.astype(np.int16)
            + np.random.default_rng(230).normal(0, 6, img.shape).astype(np.int16),
            0,
            255,
        ).astype(np.uint8),
    )
    yield "partial-crop", img[170:].copy()
    damaged = img.copy()
    damaged[:190, :300] = 255
    yield "missing-cross", damaged
    yield "severe-blur", cv2.GaussianBlur(img, (81, 81), 18)


def check(
    reader, image, art, issued, truth, dpi, case, folder, reference, exclusion_bank=None
):
    start = perf_counter()
    small = cv2.resize(image, (620, 877), interpolation=cv2.INTER_AREA)
    quality = {
        "shortEdgePx": min(image.shape),
        "laplacianVariance": round(float(cv2.Laplacian(small, cv2.CV_32F).var()), 3),
    }
    frame = reader.read_registered_page(image, truth.page - 1)
    read = frame.read
    row = {
        "serial": truth.serial,
        "page": truth.page,
        "template": truth.template,
        "revision": art.revision,
        "case": case,
        "dpi": dpi,
        "sourceQuality": quality,
        "sourceHash": frame.source_sha256,
        "canonicalHash": frame.canonical_sha256,
        "diagnostics": read.to_dict(),
        "identity": "hold",
        "geometry": "hold",
    }
    try:
        row["residualPx"] = frame.verify(art, issued)
    except GeometryValidationError as exc:
        row["reason"] = [str(exc)] + error_codes(read)
        return row
    if (
        read.identity.page_number != truth.page
        or read.identity.booklet_serial != truth.serial
    ):
        raise ValueError("Wrong identity accepted")
    n = read.identity.page_number
    canonical = frame.canonical
    row.update(
        identity="correct",
        role=art.page_role(n),
        geometryDigest=art.layout["geometryDigest"],
        artworkRevision=art.layout["artworkRevision"],
        headerSymbols=len(read.symbols),
        coverSymbols=len(read.extra_symbols),
    )
    details = measure(canonical, art, n, exclusion_bank, capture=reference is not None)
    row["options"] = details
    row["fields"] = len(art.page_fields(n))
    row["geometry"] = (
        "aligned" if all(d["aligned"] and not d["clipped"] for d in details) else "hold"
    )
    if not details:
        row["geometry"] = "registered-no-fields"
    row["measurementRelease"] = (
        "hold: no label exclusion or physical profile" if details else "no fields"
    )
    if quality["shortEdgePx"] < 180 or quality["laplacianVariance"] < 1:
        row["geometry"] = "hold"
        row["reason"] = ["source-quality"]
    if case == "clean" and reference:
        raw = render_pdf_page(reference, n - 1, 300)
        row["registeredArtwork"] = compare(raw, canonical, reader.layout)
        if n in SAMPLES[issued["expectedPageCount"]]:
            for kind, data in (
                ("reference", raw),
                ("generated", image),
                ("registered", canonical),
            ):
                if not cv2.imwrite(str(folder / f"page-{n:02d}-{kind}.png"), data):
                    raise OSError("Cannot write evidence")
        if details:
            template = art.to_page_template(n)
            m = art.page_fields(n)[0]["options"][0]["measurement"]
            profile = Calibration(
                template.layout_version,
                template.revision,
                "SYNTHETIC_ONLY",
                m["inner"],
                m["ringInner"],
                m["ringOuter"],
                m["backgroundInner"],
                m["backgroundOuter"],
                0.09,
                0.4,
                0.55,
                0.1,
                180,
                1,
                0.15,
                250,
            )
            result = observe_fields(canonical, read, template, profile)
            if len(result.observations) != row["fields"] or any(
                o.value is not None or "geometry_smoke_only" not in o.review_codes
                for o in result.observations
            ):
                raise ValueError("Incomplete adapter conversion")
            row["syntheticSmokeFields"] = len(result.observations)
            row["postWarpQuality"] = result.quality.metrics
    row["timeMs"] = round((perf_counter() - start) * 1000, 1)
    return row


def main():
    manifest = OUT / "generated/issuance-manifest.json"
    report = json.loads((OUT / "generated/render-report.json").read_bytes())
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != report["manifestSha256"]:
        raise ValueError("Manifest drift after issuance")
    reader = BookletPageReader()
    booklets = Booklets(OUT / "generated", 300)
    rows = []
    stencils = {}
    started = perf_counter()
    for issued in booklets.manifest["booklets"]:
        serial, code = issued["bookletSerial"], issued["templateCode"]
        art = load_geometry(code, expected_revision=issued["geometryRevision"])
        folder = OUT / code
        folder.mkdir(exist_ok=True)
        first = serial == booklets.serials(code)[0]
        reference = (
            PACKAGE / art.layout["provenance"]["sourceReferencePdf"] if first else None
        )
        renders = [r for r in report["booklets"] if r["bookletSerial"] == serial]
        if (
            len(renders) != 1
            or renders[0].get("geometryDigest") != art.layout["geometryDigest"]
        ):
            raise ValueError("Unbound renderer revision")
        pdf = booklets._paths[serial]
        pdf_hash = hashlib.sha256(pdf.read_bytes()).hexdigest()
        with pymupdf.open(pdf) as doc:
            if len(doc) != issued["expectedPageCount"]:
                raise ValueError("Wrong PDF length")
            for n, pg in enumerate(doc, 1):
                if (
                    pg.rotation
                    or pg.cropbox_position != (0, 0)
                    or max(
                        abs(pg.rect.width - 595.2756), abs(pg.rect.height - 841.8898)
                    )
                    > 0.75
                ):
                    raise ValueError("Unexpected crop, dimensions or rotation")
                truth = booklets.by_key[(serial, n)]
                img = booklets.image(serial, n)
                row = check(
                    reader,
                    img,
                    art,
                    issued,
                    truth,
                    300,
                    "clean",
                    folder,
                    reference,
                    stencils.setdefault(code, {}),
                )
                row.update(
                    pdfSha256=pdf_hash,
                    mediaBox=list(pg.mediabox),
                    cropBox=list(pg.cropbox),
                    rotation=pg.rotation,
                )
                rows.append(row)
                print(serial, n, row["identity"], row["geometry"], flush=True)
                if first and n in (1, 3, 8, 16 if len(doc) == 34 else 14):
                    for dpi in (150, 200, 600):
                        rows.append(
                            check(
                                reader,
                                render_pdf_page(pdf, n - 1, dpi),
                                art,
                                issued,
                                truth,
                                dpi,
                                "resolution",
                                folder,
                                None,
                            )
                        )
                if first and n == 3:
                    for case, variation in variations(img):
                        rows.append(
                            check(
                                reader,
                                variation,
                                art,
                                issued,
                                truth,
                                300,
                                case,
                                folder,
                                None,
                            )
                        )
        (folder / (serial + ".json")).write_text(
            json.dumps([r for r in rows if r["serial"] == serial], indent=1)
        )
    clean = [r for r in rows if r["case"] == "clean"]
    details = [d for r in clean for d in r.get("options", [])]
    errors = [d["deviationPt"] for d in details if "deviationPt" in d]
    summary = {
        "cleanPages": len(clean),
        "identities": sum(r["identity"] == "correct" for r in clean),
        "headerSymbols": sum(r.get("headerSymbols", 0) for r in clean),
        "coverSymbols": sum(r.get("coverSymbols", 0) for r in clean),
        "fields": sum(r.get("fields", 0) for r in clean),
        "options": len(details),
        "aligned": sum(d["aligned"] for d in details),
        "clipped": sum(bool(d["clipped"]) for d in details),
        "fitted": len(errors),
        "deviationPt": metrics(errors),
        "deviationMm": metrics([v * 25.4 / 72 for v in errors]),
        "deviationPx": metrics([v * SCALE for v in errors]),
        "radiusFraction": metrics(
            [d["radiusFraction"] for d in details if "radiusFraction" in d]
        ),
        "crossResidualPx": metrics(
            [r["residualPx"] for r in clean if "residualPx" in r]
        ),
        "elapsedSec": round(perf_counter() - started, 2),
        "peakMiB": peak_memory_mib(),
    }
    summary.update(
        innerInkOptions=sum(d["printedInnerInkPx"] > 0 for d in details),
        backgroundInkOptions=sum(d["backgroundInkPx"] > 0 for d in details),
        smokeFields=sum(r.get("syntheticSmokeFields", 0) for r in clean),
        measurementRelease="HOLD",
    )
    probes = [d["blankStencilProbe"] for d in details if "blankStencilProbe" in d]
    summary["blankStencilProbe"] = {
        "options": len(probes),
        "nonempty": sum(
            p["retainedInnerPx"] > 0 and p["backgroundPx"] > 0 for p in probes
        ),
        "innerInk": sum(p["residualInnerInkPx"] > 0 for p in probes),
        "backgroundInk": sum(p["residualBackgroundInkPx"] > 0 for p in probes),
        "minRetainedInnerPx": min((p["retainedInnerPx"] for p in probes), default=0),
    }
    checks = acceptance(rows, summary)
    print(summary, checks)
    (OUT / "validation-report.json").write_text(
        json.dumps({"summary": summary, "checks": checks, "pages": rows}, indent=1)
    )
    return 0 if all(checks.values()) else 1


def acceptance(rows, summary):
    """Regression gates for this reviewed four-booklet fixture, not mark acceptance."""
    from collections import Counter

    clean = [r for r in rows if r["case"] == "clean"]
    counts = Counter(r["serial"] for r in clean)
    samples = {
        (r["serial"], r["page"], r["dpi"]) for r in rows if r["case"] == "resolution"
    }
    first = {r["serial"] for r in clean if "registeredArtwork" in r}
    expected = {
        (s, n, dpi)
        for s in first
        for n in (1, 3, 8, 16 if counts[s] == 34 else 14)
        for dpi in (150, 200, 600)
    }
    negatives = {"partial-crop", "missing-cross", "severe-blur"}
    benign = {
        "rotation90",
        "skew",
        "scale",
        "translation",
        "perspective",
        "margins",
        "grayscale",
        "contrast",
        "noise",
    }
    variants = [
        (r["serial"], r["case"])
        for r in rows
        if r["case"] not in ("clean", "resolution")
    ]
    return {
        "issued": sorted(counts.values()) == [26, 26, 34, 34]
        and len({(r["serial"], r["page"]) for r in clean}) == 120,
        "clean": summary["identities"] == 120
        and summary["headerSymbols"] == 360
        and summary["coverSymbols"] == 4,
        "fields": summary["fields"] == 304 and summary["smokeFields"] == 152,
        "outlines": summary["aligned"]
        == summary["fitted"]
        == summary["options"]
        == 2004
        and summary["clipped"] == 0,
        "registeredComparisons": sum("registeredArtwork" in r for r in clean) == 60,
        "resolution": samples == expected and len(samples) == 24 and len(rows) == 168,
        "variations": Counter(variants)
        == Counter((s, c) for s in first for c in negatives | benign),
        "blankStencilCoverage": summary["blankStencilProbe"]["options"] == 1002,
        "validRestored": all(
            r["geometry"] == ("aligned" if r.get("fields") else "registered-no-fields")
            and r["identity"] == "correct"
            for r in rows
            if r["case"] not in negatives
        ),
        "invalidHeld": all(
            r["geometry"] == r["identity"] == "hold" and r.get("reason")
            for r in rows
            if r["case"] in negatives
        ),
    }


if __name__ == "__main__":
    sys.exit(main())
