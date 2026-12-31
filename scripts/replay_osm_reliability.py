"""Re-evaluate only the two identified historical failures. No optimization."""
from dataclasses import asdict
import json

import cv2
import numpy as np

from validate_osm_measurement import (ARCHIVE, HELD, INK, MASK_DIR, SEEDS, BookletPageReader,
    _samples, issuance, iter_pdf_pages, load_geometry, marked, save_sample, verified)
from osm_reliability_fixtures import OUT
from src.reliable_omr.booklet.measurement import BLANKS
from src.reliable_omr.booklet.reliability import assess


def run():
    folder = OUT/"outliers"
    folder.mkdir()
    code = next(iter(HELD))
    serial, digest = HELD[code]
    expected = json.loads(verified(OUT.parent/"phase-2b1/held-out/validation.json",
        "dff373ebb9bf2d5ff8a4741072b81177868073deda3ddd11124dc73c6ec09a6c"))
    b = issuance(serial)
    art = load_geometry(code, expected_revision=b["geometryRevision"])
    pack = (MASK_DIR/(code+".mask")).read_bytes()
    reader = BookletPageReader()
    rng = np.random.default_rng([SEEDS["held-out"], int(serial)])
    pdf = verified(ARCHIVE/f"TEST_ONLY_{code}_{serial}.pdf", digest)
    results = {}
    for n, src in enumerate(iter_pdf_pages(pdf, 300, 34, 60000000), 1):
        if n>18:
            break
        if not art.page_fields(n):
            continue
        template = art.to_page_template(n)
        clean = reader.read_registered_page(src)
        for case in INK:
            image = marked(src, template, clean, case, rng)
            if (n, case) not in ((16, "partial"), (18, "over-label")):
                continue
            frame = reader.read_registered_page(image)
            p = next(p for p in expected["pages"] if (p["serial"],p["page"],p["case"])==(serial,n,case))
            assert (frame.source_sha256, frame.canonical_sha256)==(p["source"],p["canonical"])
            ref = cv2.imread(str(OUT/"references"/f"{BLANKS[code][0]}-{n}.png"), 0)
            a = assess(frame, b, pack, ref)
            g = next(g for g in a.groups if g["kind"]=="longPart")
            samples, _ = _samples(art, template, pack)
            for i, e in enumerate(g["evidence"], 1):
                s = samples[g["field"], e["option"]]
                w = s.window
                orig, crop = ref[w.roi], frame.canonical[w.roi]
                d = cv2.subtract(orig, crop)
                stem = f"p{n}-{i}"
                save_sample(folder, stem, crop, s)
                overlay = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
                overlay[s.inner & (d>=16)] = (84,177,29)
                overlay[s.excluded & (d>=16)] = (245,139,22)
                glyph = (orig<128) & w.interior
                e["glyphInk"] = int(d[glyph].sum())
                e["dilationInk"] = int(d[s.excluded & ~glyph].sum())
                # Undo only the coordinate mapping for a raw-source comparison; no second warp.
                q = np.linalg.inv(frame.read.registration.transform) @ np.array(
                               [*next(o.center_px for f in template.fields if f.field_id==g["field"]
                                      for o in f.options if o.label==e["option"]), 1])
                x, y = np.rint(q[:2]/q[2]).astype(int)
                roi = np.s_[y-19:y+20, x-19:x+20]
                e["sourceCropChange"] = int(cv2.subtract(src[roi], image[roi]).sum())
                e["warpedFootprintChange"] = int(d[w.footprint].sum())
                for name, img in (("difference",d), ("blank",orig), ("corrected",overlay)):
                    assert cv2.imwrite(str(folder/f"{stem}-{name}.png"), img)
            results[str(n)] = dict(source=p["source"], canonical=p["canonical"],
                                   **{**g, "decision":asdict(g["decision"])})
    (folder/"regression.json").write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))
    assert results["16"]["raw"]=="filled" and results["16"]["decision"]["state"]=="AMBIGUOUS_COMPETITOR"
    loss = results["18"]["evidence"][1]
    assert (loss["geometric"], loss["observable"])==(1279,7183)
    assert results["18"]["decision"]["position"] is None


if __name__=="__main__":
    run()
