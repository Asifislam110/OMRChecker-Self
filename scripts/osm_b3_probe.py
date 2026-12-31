"""Development only: compare two local estimators and inspect the input-only vetoes."""
import cv2
import json
import numpy as np
import pymupdf
from collections import Counter
from osm_b3_identity import read_test, BookletPageReader
from osm_b3_prints import OUT, OLD, manifest, pdf_path
from osm_reliability_fixtures import setup, raster
from osm_b3_profile import evaluate, BLANKS


def run():
    results = []
    for b in manifest()["booklets"][:2]:
        art,pack,_ = setup(b)
        ref = cv2.imread(str(OLD/f"references/{BLANKS[art.template_id][0]}-3.png"),0)
        with pymupdf.open(pdf_path(b)) as doc:
            for kind in ("native","shift","jpeg","dpi"):
                img = raster(doc,3,200 if kind=="dpi" else 300).copy()
                if kind=="shift":
                    img[1620:2320] = np.roll(img[1620:2320],(-1,2),axis=(0,1))
                if kind=="jpeg":
                    img = cv2.imdecode(cv2.imencode(".jpg",img,[cv2.IMWRITE_JPEG_QUALITY,85])[1],0)
                frame,_ = read_test(BookletPageReader(),img,b)
                result = evaluate(frame,b,pack,ref)
                q = result.quality or {}
                record = dict(code=art.template_id,kind=kind,holds=result.holds,quality=q,phase=[],
                              states=Counter(g["decision"].state for g in result.groups),
                              reasons=Counter(r for g in result.groups for r in g["decision"].reasons))
                for entry in q.get("local",{}).values():
                    for x,y in entry["fit"]:
                        sl = np.s_[y-18:y+19,x-18:x+19]
                        record["phase"].append(cv2.phaseCorrelate(ref[sl].astype("float32"),
                                                                  frame.canonical[sl].astype("float32")))
                results.append(record)
                print(art.template_id, kind, result.holds, record["states"],record["reasons"],
                      [round(v["minCorrelation"],3) for v in q.get("local",{}).values()],flush=True)
    (OUT/"probe.json").write_text(json.dumps(results,indent=1))


if __name__=="__main__":
    run()
