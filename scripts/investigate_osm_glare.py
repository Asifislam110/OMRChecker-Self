"""Recount the pre-profile signal, including actual pixels, not just issue flags."""
import json

import cv2
import numpy as np

from build_osm_masks import ROOT, ARCHIVE, verified, issuance
from validate_osm_measurement import HELD, MASK_DIR, BookletPageReader, load_geometry, iter_pdf_pages, _samples
from src.reliable_omr.definition import load_sheet_definition
from src.reliable_omr.quality import assess_input_quality

DEST = ROOT / "artifacts/osm/phase-2b2"
SMOKE = {"quality": dict(min_short_edge_px={"scanner": 180}, min_blur_variance={"scanner": 1},
                         glare_threshold=250, max_glare_fraction=.15)}


def heatmap(folder, name, gray, regions=None, definition=SMOKE):
    report = assess_input_quality(gray, definition, "scanner")
    t = definition["quality"]["glare_threshold"]
    local = cv2.GaussianBlur(gray, (0, 0), max(5, min(gray.shape)/120))
    hot = gray >= t
    if np.percentile(gray, 60) >= t - 5:
        hot &= cv2.subtract(gray, local) >= 12
    assert round(hot.mean(), 6) == report.metrics["glare_fraction"]
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    overlay[hot] = (30, 60, 235)
    assert cv2.imwrite(str(folder/f"{name}.png"), overlay)
    zones = {}
    for key, mask in (regions or {}).items():
        zones[key] = [int(hot[mask].sum()), int(gray[mask].size)]
    return dict(name=name, **report.metrics, flagged=int(hot.sum()), threshold=t,
                white=int((gray == 255).sum()), regions=zones, issues=[i.code for i in report.issues])


def zones(gray, samples):
    # Regions need not be disjoint: denominators are per region.
    masks = {k: np.zeros_like(gray, bool) for k in ("footprint", "protected", "usable", "ring", "paper")}
    for s in samples.values():
        w = s.window
        for k, m in zip(masks, (w.footprint, s.excluded, s.inner, w.ring, w.background)):
            masks[k][w.roi] |= m
    masks.update(header=np.s_[:450, :], other=~masks["footprint"], lower=np.s_[2550:, :])
    return masks


def main():
    out = DEST/"heatmaps"
    out.mkdir(exist_ok=True)
    reader = BookletPageReader()
    rows = []
    for code, (serial, digest) in HELD.items():
        issued = issuance(serial)
        art = load_geometry(code, expected_revision=issued["geometryRevision"])
        pack = (MASK_DIR/(code+".mask")).read_bytes()
        pdf = verified(ARCHIVE/f"TEST_ONLY_{code}_{serial}.pdf", digest)
        for n, image in enumerate(iter_pdf_pages(pdf, 300, 34, 60000000), 1):
            if n > 8:
                break
            if n not in (1, 3, 8):
                continue
            frame = reader.read_registered_page(image)
            frame.verify(art, issued)
            samples, _ = _samples(art, art.to_page_template(n), pack)
            name = f"{serial}-p{n}"
            gray = frame.canonical
            rows.append(heatmap(out, name+"-source", image))
            rows.append(heatmap(out, name, gray, zones(gray, samples)))
            print(name, rows[-1], flush=True)
            if n == 3:
                # Ablation for diagnosis only. Never feed the whitened image into the reader.
                ablated = gray.copy()
                for s in samples.values():
                    ablated[s.window.roi][s.excluded] = 255
                rows.append(heatmap(out, name+"-no-glyphs", ablated))
    base = ROOT/"docs/osm/evidence/school-baseline"
    for name, item in json.loads((base/"before.json").read_bytes()).items():
        raw = verified(base/name, item["input"])
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), 0)
        if img is not None:
            rows.append(heatmap(out, "school-"+name[:-4], img, definition=load_sheet_definition()))
    rows.append(heatmap(out, "white-control", np.full((3508, 2480), 255, np.uint8)))
    (out/"regions.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
