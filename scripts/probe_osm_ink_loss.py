"""Replay two worst-case diagnostic crops; never modify the frozen validation evidence."""
import json
import numpy as np
from validate_osm_measurement import (ARCHIVE, HELD, INK, MASK_DIR, OUT, REVISIONS, SEEDS,
                                      BookletPageReader, _samples, issuance, iter_pdf_pages,
                                      load_geometry, marked, measure_registered, save_sample, verified)

def main():
    folder = OUT/"probes"
    folder.mkdir(exist_ok=True)
    code = "BISE-SGD-MATRIC-MATH-34"
    serial, digest = HELD[code]
    evidence = json.loads((OUT/"held-out/validation.json").read_bytes())
    art = load_geometry(code, expected_revision=REVISIONS[code][0])
    pack = (MASK_DIR/(code+".mask")).read_bytes()
    rng = np.random.default_rng([SEEDS["held-out"], int(serial)])
    reader = BookletPageReader()
    pdf = verified(ARCHIVE/f"TEST_ONLY_{code}_{serial}.pdf", digest)
    found = []
    for n, image in enumerate(iter_pdf_pages(pdf, 300, 34, 60000000), 1):
        if n > 18:
            break
        if not art.page_fields(n):
            continue
        template = art.to_page_template(n)
        clean = reader.read_registered_page(image)
        for case in INK:
            source = marked(image, template, clean, case, rng)
            if (n, case) not in ((16, "partial"), (18, "over-label")):
                continue
            frame = reader.read_registered_page(source)
            truth = next(p for p in evidence["pages"] if (p["serial"],p["page"],p["case"]) == (serial,n,case))
            assert frame.source_sha256 == truth["source"] and frame.canonical_sha256 == truth["canonical"]
            samples, _ = _samples(art, template, pack)
            result = measure_registered(frame, issuance(serial), pack)
            obs = next(o for o in result.page.observations if o.field.kind == "longPart")
            assert obs.value is None
            print(n, case, "source and canonical hashes matched", obs.raw.status.value, obs.review_codes)
            for i, opt in enumerate(obs.field.options, 1):
                if n == 18 and i == 1:
                    continue
                s = samples[obs.field.field_id, opt.label]
                crop = frame.canonical[s.window.roi]
                delta = np.maximum(clean.canonical[s.window.roi].astype(np.int16) - crop, 0)
                stem = "loss" if n == 18 else f"partial-{i}"
                save_sample(folder, stem, crop, s)
                found.append(dict(stem=stem, inner=int(delta[s.window.interior].sum()),
                                  kept=int(delta[s.inner].sum()), valueSuppressed=obs.value is None,
                                  holds=obs.review_codes, canonical=frame.canonical_sha256))
    assert len(found) == 3
    (folder/"replay.json").write_text(json.dumps(found, indent=2))

if __name__ == "__main__":
    main()

