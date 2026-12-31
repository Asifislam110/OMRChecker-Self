"""Phase 2B.1 synthetic diagnostics only. No selected values in the evidence."""
import csv
import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from build_osm_masks import ARCHIVE, ROOT, issuance, verified
from run_osm_geometry import variations
from src.reliable_omr import bubbles
from src.reliable_omr.booklet.geometry import REVISIONS, load_geometry
from src.reliable_omr.booklet.measurement import (
    BLANKS, MASK_DIR, PROFILE, _samples, binding, measure_registered,
)
from src.reliable_omr.booklet.reader import BookletPageReader
from src.reliable_omr.imaging import iter_pdf_pages
from src.reliable_omr.types import MarkStatus

OUT = ROOT / "artifacts/osm/phase-2b1"
HELD = {
    "BISE-SGD-MATRIC-MATH-34": ("000920102", "14a90afae2711efb144075b0c7cd9c9360ffa20fb247a0e5510fe80314eedea7"),
    "BISE-SGD-MATRIC-SCIENCE-26": ("000920202", "de915e76a6676b74705f01d2d7719db8f729ea1c80360635704d2f6a3ea93eec"),
}
SEEDS = {"development": 21017, "held-out": 291203}
INK = ("full", "light", "partial", "off-centre", "tick", "cross", "erasure",
       "stray", "over-label", "multiple", "adjacent", "single")
STRESS = ("offset", "low-contrast", "blur", "jpeg", "rotation90", "skew", "scale",
          "perspective", "150dpi", "200dpi", "600dpi")
cv2.setNumThreads(2)


def marked(source, template, frame, case, rng):
    """Draw on the source, never on the sealed measurement frame."""
    result = source.copy()
    inv = np.linalg.inv(frame.read.registration.transform)
    for group in template.fields:
        for i, opt in enumerate(group.options):
            if (case == "single" and i) or (case in ("multiple", "adjacent") and i > 1):
                continue
            point = inv @ [*opt.center_px, 1]
            x, y = point[:2] / point[2]
            r = opt.radius_px
            x, y = np.rint([x, y] + rng.uniform(-1.0, 1.0, 2)).astype(int)
            crop = result[y-40:y+41, x-40:x+41]
            layer = np.full_like(crop, 255)
            if case in ("tick", "cross", "stray", "over-label"):
                strokes = {
                    "tick": [[(-.6, 0), (-.2, .4), (.65, -.55)]],
                    "cross": [[(-.5, -.5), (.5, .5)], [(-.5, .5), (.5, -.5)]],
                    "stray": [[(.46, -.15), (.7, .1)]],
                    "over-label": [[(-.38, 0), (.38, 0)]],
                }[case]
                for line in strokes:
                    cv2.polylines(layer, [np.rint(40 + r * np.array(line)).astype(np.int32)],
                                  False, 28, 2 if case == "stray" else 4, cv2.LINE_AA)
            elif case == "adjacent" and i == 1:
                # From the facing edge of the adjacent option into its paper band.
                dx, dy = np.subtract(group.options[0].center_px, opt.center_px)
                direction = np.array([dx, dy]) / np.hypot(dx, dy)
                cv2.circle(layer, tuple(np.rint(40 + 1.14*r*direction).astype(int)), 5, 0, -1)
            else:
                shade = {"light": 172, "erasure": 220}.get(case, 18)
                fraction = {"partial": .32, "off-centre": .40}.get(case, .73)
                center = (40 + round(.42*r) if case == "off-centre" else 40, 40)
                cv2.circle(layer, center, round(fraction*r), shade, -1, cv2.LINE_AA)
                if case == "erasure":
                    layer[rng.random(layer.shape) < .4] = 255
            np.minimum(crop, layer, out=crop)
    return result


def challenges(source, pdf, n, frame, template, rng):
    # Local shift relative to the registered crosses, not just a translated page.
    shifted = source.copy()
    inv = np.linalg.inv(frame.read.registration.transform)
    for f in template.fields:
        for opt in f.options:
            p = inv @ [*opt.center_px, 1]
            x, y = np.rint(p[:2]/p[2]).astype(int)
            k = int(opt.radius_px * .8)
            shifted[y-k:y+k, x-k:x+k] = source[y-k+1:y+k+1, x-k-1:x+k-1]
    yield "offset", shifted
    for name, img in variations(source):
        if name in ("rotation90", "skew", "scale", "perspective"):
            yield name, img
        if name == "perspective":
            break
    yield "low-contrast", cv2.convertScaleAbs(source, alpha=.44, beta=135)
    yield "blur", cv2.GaussianBlur(source, (11, 11), 2.1)
    yield "jpeg", cv2.imdecode(cv2.imencode(".jpg", source, [cv2.IMWRITE_JPEG_QUALITY, 42])[1], 0)
    import pymupdf
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        for dpi in (150, 200, 600):
            pix = doc[n-1].get_pixmap(matrix=pymupdf.Matrix(dpi/72, dpi/72), colorspace=pymupdf.csGRAY)
            yield f"{dpi}dpi", np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)


def save_sample(out, stem, crop, sample):
    w = sample.window
    overlay = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    for region, color in [(sample.inner, (125, 196, 40)), (sample.excluded, (70, 105, 245)),
                          (w.background, (230, 145, 39)), (w.ring, (204, 185, 180))]:
        overlay[region] = .42 * overlay[region] + .58 * np.array(color)
    for suffix, img in (("raw", crop), ("overlay", overlay), ("mask", sample.excluded.astype(np.uint8)*255)):
        if not cv2.imwrite(str(out / f"{stem}-{suffix}.png"), img):
            raise IOError(stem)


def record(folder, art, issued, template, pack, samples, profile, case, frame, blank, rows, pages, groups):
    n = template.page_number
    info = dict(serial=issued["bookletSerial"], page=n, case=case)
    result = measure_registered(frame, issued, pack)
    pages.append(dict(**info, holds=result.holds, source=frame.source_sha256,
                      canonical=frame.canonical_sha256, fields=len(template.fields),
                      measured=result.page is not None))
    if result.page is None:
        return
    assert result.page.page_number == n
    gray = frame.canonical
    c = asdict(profile)
    for field, obs, raw in zip(template.fields, result.page.observations, art.page_fields(n), strict=True):
        assert obs.value is None and "geometry_smoke_only" in obs.review_codes
        reasons = [v for v in obs.review_codes if v != "geometry_smoke_only"]
        old = []
        for i, (opt, item, geometry) in enumerate(zip(field.options, obs.raw.bubbles, raw["options"], strict=True)):
            key = field.field_id, opt.label
            s = samples[key]
            w = s.window
            crop = gray[w.roi]
            stats = result.evidence[key]
            legacy = bubbles.extract_bubble_features(gray, opt.center_px, opt.radius_px, c)
            old.append(bubbles.classify_bubble(opt.label, opt.center_px, opt.radius_px, legacy, c))
            yy, xx = np.ogrid[w.roi]
            d = np.hypot(xx-opt.center_px[0], yy-opt.center_px[1])/opt.radius_px
            old_bg = (d >= profile.background_inner_ratio) & (d <= profile.background_outer_ratio)
            delta = np.maximum(blank[w.roi].astype(np.int16) - crop, 0) if case in INK else np.zeros_like(crop)
            data = dict(**info, field=field.field_id, kind=field.kind, option=opt.label,
                        shape=geometry["shape"], **stats,
                        oldInnerInkPx=int(((d <= profile.inner_radius_ratio) & (crop < 128)).sum()),
                        oldBackgroundInkPx=int((old_bg & (crop < 128)).sum()),
                        oldFill=legacy.fill_score, newFill=item.features.fill_score,
                        addedInk=int(delta[w.interior].sum()), keptInk=int(delta[s.inner].sum()),
                        footprintInk=int(delta[w.footprint].sum()),
                        quality="|".join(r.code for r in item.review_reasons if r.severity == "error"))
            rows.append(data)
            stem = f"{issued['expectedPageCount']}-{field.kind}-{case}"
            if (case == "blank" or (field.kind in ("mcq", "romanTag") and case in INK + ("offset","blur"))) and (
                i == (1 if case == "adjacent" else 0)) and not (folder/f"{stem}-raw.png").exists():
                save_sample(folder, stem, crop, s)
        before = bubbles.resolve_mark_group(field.field_id, old, c)
        group = dict(**info, field=field.field_id, holds=reasons,
                     invalid="invalid_bubble_region" in reasons)
        if case not in INK:
            group.update(oldFalse=int(before.status == MarkStatus.FILLED),
                         newFalse=int(obs.raw.status == MarkStatus.FILLED))
        if group["invalid"]:
            assert obs.raw.status == MarkStatus.INVALID and obs.raw.answer is None
        groups.append(group)


_development_rng = np.random.default_rng(SEEDS['development'])


def run_layout(job):
    split, code, serial, digest = job
    folder = OUT / split
    folder.mkdir(exist_ok=True)
    images = folder/"images"
    images.mkdir(exist_ok=True)
    reader = BookletPageReader()
    rng = np.random.default_rng([SEEDS[split], int(serial)]) if split == 'held-out' else _development_rng
    rows, pages, groups, layouts = [], [], [], []
    art = load_geometry(code, expected_revision=REVISIONS[code][0])
    pack = (MASK_DIR/(code+".mask")).read_bytes()
    layouts.append(dict(**binding(art), serial=serial, input=digest,
                        maskSha256=hashlib.sha256(pack).hexdigest()))
    issued = issuance(serial)
    pdf = verified(ARCHIVE / f"TEST_ONLY_{code}_{serial}.pdf", digest)
    examples = {1, 3, 8, next(f["page"] for f in art.layout["fields"] if f["kind"] == "longNumber")}
    for n, source in enumerate(iter_pdf_pages(pdf, 300, issued["expectedPageCount"], 60_000_000), 1):
        if not art.page_fields(n) or (split == "development" and n not in examples):
            continue
        template = art.to_page_template(n)
        samples, profile = _samples(art, template, pack)
        clean = reader.read_registered_page(source)
        clean.verify(art, issued)
        def evaluate(case, frame):
            record(images, art, issued, template, pack, samples, profile, case, frame,
                   clean.canonical, rows, pages, groups)
        evaluate("blank", clean)
        if n in examples:
            cv2.imwrite(str(images/f"{issued['expectedPageCount']}-page-{n}.png"), source)
        for case in INK:
            evaluate(case, reader.read_registered_page(marked(source, template, clean, case, rng)))
        if n in examples:
            for case, altered in challenges(source, pdf, n, clean, template, rng):
                evaluate(case, reader.read_registered_page(altered))
        print(split, serial, n, len(rows), len(groups), flush=True)
    return rows, pages, groups, layouts


def run(split):
    from concurrent.futures import ProcessPoolExecutor
    configs = BLANKS if split == "development" else HELD
    folder = OUT / split
    rows, pages, groups, layouts = [], [], [], []
    jobs = [(split, code, *pair) for code, pair in configs.items()]
    with ProcessPoolExecutor(max_workers=2) as workers:
        for result in (workers.map(run_layout, jobs) if split == 'held-out' else map(run_layout, jobs)):
            for target, values in zip((rows, pages, groups, layouts), result, strict=True):
                target.extend(values)
    with (folder/"options.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(split=split, seed=SEEDS[split], profile=PROFILE, layouts=layouts, pages=pages, groups=groups,
                   options=Counter(r["case"] for r in rows), pageHolds=Counter(h for p in pages for h in p["holds"]),
                   groupHolds=Counter(h for g in groups for h in g["holds"]))
    (folder/"validation.json").write_text(json.dumps(summary, indent=1))
    print(summary["options"], summary["pageHolds"], summary["groupHolds"])
    if split == "held-out":
        expected = {(serial, f["page"], f["fieldId"], o["label"])
                    for code, (serial, _) in HELD.items()
                    for f in load_geometry(code, expected_revision=REVISIONS[code][0]).layout["fields"]
                    for o in f["options"]}
        assert len(expected) == 1002 and len({k[:3] for k in expected}) == 152
        for case in ("blank", *INK):
            actual = [(r["serial"], r["page"], r["field"], r["option"]) for r in rows if r["case"] == case]
            assert set(actual) == expected and len(actual) == len(expected), case
            assert sum(g["case"] == case for g in groups) == 152
        assert all(sum(p["case"] == case for p in pages) == 8 for case in STRESS)
        assert not any(g["newFalse"] or g["holds"] for g in groups if g["case"] == "blank")
        assert not any(r["innerInkPx"] or r["backgroundInkPx"] for r in rows if r["case"] == "blank")


if __name__ == "__main__":
    run(sys.argv[1])

