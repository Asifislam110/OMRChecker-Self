"""Digital-only perturbation study. No decisions or training on new holdout."""
import json

import cv2
import numpy as np
import pymupdf

from osm_reliability_fixtures import OUT, SPLITS, inputs, setup, draw, pattern, raster, alter
from src.reliable_omr.booklet.measurement import BLANKS, _samples
from src.reliable_omr.booklet.reader import BookletPageReader


def run():
    rows = []
    for split in ("development", "calibration"):
        reader = BookletPageReader()
        for b in inputs(split):
            art, pack, path = setup(b)
            serial = b["bookletSerial"]
            rng = np.random.default_rng([SPLITS[split][1], int(serial)])
            with pymupdf.open(path) as pdf:
                for n in (1, 3, 8, next(f["page"] for f in art.layout["fields"] if f["kind"]=="longNumber")):
                    template = art.to_page_template(n)
                    samples, _ = _samples(art, template, pack)
                    src = raster(pdf, n)
                    frame = reader.read_registered_page(src)
                    frame.verify(art, b)
                    blank = cv2.imread(str(OUT/"references"/f"{BLANKS[art.template_id][0]}-{n}.png"), 0)
                    for case in (["blank", "thin", "mixed"] + (["local-0.25", "local-0.5", "local-1",
                                 "contrast", "jpeg", "group-glare"] if n == 3 else [])):
                        is_ink = case in ("thin", "mixed")
                        truth = pattern(template, case if is_ink else "blank", rng)
                        source = draw(src, template, frame, truth, rng, variant=split=="calibration") if is_ink else (
                            src if case=="blank" else alter(src, frame, template, case))
                        observed = reader.read_registered_page(source)
                        observed.verify(art, b)
                        for key, s in samples.items():
                            w = s.window
                            ref = blank[w.roi]
                            gray = observed.canonical[w.roi]
                            brighter = cv2.subtract(gray, ref)
                            darker = cv2.subtract(ref, gray)
                            ring = w.ring & (ref < 180)
                            rows.append(dict(split=split, serial=serial, page=n, field=key[0], option=key[1],
                                             case=case, ink=truth.get(key), source=observed.source_sha256,
                                             canonical=observed.canonical_sha256, usable=int(s.inner.sum()),
                                             area=float(s.inner.sum()/w.interior.sum()),
                                             paper=float(np.median(gray[w.background])),
                                             ringLoss=float(brighter[ring].mean()),
                                             lostPrint=int((brighter[w.interior | w.ring] >= 32).sum()),
                                             observable=int(darker[w.interior].sum()),
                                             protected=int(darker[s.excluded].sum()),
                                             significant=int((darker[w.interior] >= 16).sum())))
                    print(split, serial, n, flush=True)
    (OUT/"calibration.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    run()
