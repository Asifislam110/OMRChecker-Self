"""Frozen pre-guard experiments. Intended marks never enter evaluate(), only the comparator."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
import json
import sys

import cv2
import numpy as np
import pymupdf

from osm_b3_identity import read_test, BookletPageReader
from osm_b3_prints import SPLITS, OUT, OLD, manifest, pdf_path
from osm_b3_freeze import audit, sha
from osm_b3_profile import evaluate, BLANKS, PROFILE, refine, bank
from osm_reliability_fixtures import setup, raster, draw, pattern, alter, PAIRS, DEFECTS
from src.reliable_omr.booklet.measurement import _samples
from src.reliable_omr.booklet.registered import fingerprint

NORMAL = ("native","dpi150","dpi200","dpi300","dpi600","jpeg95","jpeg85","jpeg70","jpeg50",
          "rotate-2","rotate-1","rotate-0.5","rotate-0.25","rotate+0.25","rotate+0.5","rotate+1","rotate+2",
          "translation","subpixel","scale0.985","scale1.012","perspective","blur","uneven","contrast",
          "combined","band","local-0.25","local-0.5","local-1","local-2")
WEAK = ("light","thin","partial","tick","cross","overlap","erasure","graphite","strong-weak",
        "double-partial","adjacent")
NEGATIVE = ("wrong-serial","missing-label","swap-label","swap-code","missing-qr","swap-qr",
            "wrong-geometry","wrong-artwork","bad-mask","missing-mask","wrong-blank","missing-blank")


def jobs(split,b):
    if split in ("development","calibration"):
        tests = ("native","band","jpeg85","local-1") if split=="development" else ("band","jpeg70","dpi200","scale0.985")
        for t in tests:
            for mark in ("blank","full","strong-weak"):
                yield 3,mark,t
    elif split=="adversarial":
        for t in DEFECTS+NEGATIVE+("band-limit","heading-only","numeral-only"):
            for mark in ("blank","thin" if t=="stroke-glare" else "full"):
                yield 3,mark,t
        for t in ("jpeg95","jpeg85","jpeg70","jpeg50","dpi150","dpi200","dpi600","band"):
            for mark in ("strong-weak","double-partial","pair-02","erasure","graphite"):
                yield 3,mark,t
    else:
        art,_,_ = setup(b)
        for n in sorted({f["page"] for f in art.layout["fields"]}):
            fields = art.to_page_template(n).fields
            yield n,"blank",""
            for i in range(max(len(f.options) for f in fields)):
                yield n,f"single-{i}",""
        for a,c in PAIRS:
            yield 3,f"pair-{a}{c}",""
        for style in WEAK:
            for condition in ("","jpeg85"):
                yield 3,style,condition
        for t in NORMAL:
            for mark in ("blank","full"):
                yield 3,mark,t


def make_plan():
    plans = {}
    for i,(split,seed) in enumerate(SPLITS.items()):
        plans[split] = [dict(serial=b["bookletSerial"],page=n,style=mark,stress=t,seed=[seed,j,k])
                        for j,b in enumerate(manifest()["booklets"][2*i:2*i+2])
                        for k,(n,mark,t) in enumerate(jobs(split,b))]
    return plans


def change(img, t, frame, template, split, other):
    h,w = img.shape
    if t.startswith("jpeg"):
        return cv2.imdecode(cv2.imencode(".jpg",img,[cv2.IMWRITE_JPEG_QUALITY,int(t[4:])])[1],0)
    if t.startswith(("rotate","scale")) or t=="combined":
        angle = float(t[6:]) if t.startswith("rotate") else (.43 if t=="combined" else 0)
        scale = float(t[5:]) if t.startswith("scale") else (.993 if t=="combined" else 1)
        m = cv2.getRotationMatrix2D((w/2,h/2),angle,scale)
        out = cv2.warpAffine(img,m,(w,h),borderValue=255)
        if t=="combined":
            out = cv2.GaussianBlur(out,(5,5),.65)
            return change(out,"jpeg85",frame,template,split,other)
        return out
    if t in ("band","band-limit","heading-only","numeral-only"):
        out = img.copy()
        dx,dy = {"development":(2,-1),"calibration":(-1,1),"held-out":(-2,1),"adversarial":(1,2)}[split]
        if t=="band-limit":
            dx = 4
        region = {"heading-only":slice(1650,1755),"numeral-only":slice(1760,2290)}.get(t,slice(1620,2320))
        out[region] = cv2.warpAffine(img[region],np.float32([[1,0,dx],[0,1,dy]]),(w,len(out[region])),borderValue=255)
        return out
    if t in ("missing-label","swap-label","swap-code","missing-qr","swap-qr"):
        out = img.copy()
        region = {"label":np.s_[385:435,2040:2280],"code":np.s_[175:340,970:1590],
                  "qr":np.s_[170:400,270:530]}[t.split("-")[1]]
        out[region] = other[region] if t.startswith("swap") else 255
        return out
    if t in DEFECTS or t in ("translation","subpixel","perspective","blur","uneven","contrast") or t.startswith("local-"):
        return alter(img,frame,template,t,False)
    return img


def run_chunk(args):
    split, items = args
    serial,n = items[0]["serial"],items[0]["page"]
    b = next(x for x in manifest()["booklets"] if x["bookletSerial"]==serial)
    art,pack,_ = setup(b)
    path = pdf_path(b)
    digest = sha(path)
    template = art.to_page_template(n)
    samples,_ = _samples(art,template,pack)
    ref = cv2.imread(str(OLD/f"references/{BLANKS[art.template_id][0]}-{n}.png"),0)
    reader = BookletPageReader()
    folder = OUT/split
    with pymupdf.open(path) as doc:
        src = raster(doc,n)
        clean,_ = read_test(reader,src,b)
        clean.verify(art,b)
        other = None
        if split=="adversarial":
            donor = next(x for x in manifest()["booklets"] if x["templateCode"]==art.template_id
                         and x["bookletSerial"].startswith("111111"))
            with pymupdf.open(pdf_path(donor)) as d:
                other = raster(d,n)
        for item in items:
            t,style = item["stress"],item["style"]
            stem = f"{serial}-{n}-{style}-{t}"
            rng = np.random.default_rng(item["seed"])
            dpi = int(t[3:]) if t.startswith("dpi") else 300
            origin = raster(doc,n,dpi) if dpi!=300 else src
            truth = pattern(template,"erasure" if style=="graphite" else style,rng)
            img = draw(origin,template,clean,truth,rng,variant=True,scale=dpi/300) if truth else origin
            if style=="graphite":
                img = np.minimum(origin,np.maximum(img,227))
            image = change(img,t,clean,template,split,other)
            frame,_ = read_test(reader,image,b) if image is not src else (clean,None)
            issued = {"wrong-serial":dict(b,bookletSerial="987654320"),
                      "wrong-geometry":dict(b,geometryDigest="0"*64),
                      "wrong-artwork":dict(b,artworkRevision="unapproved")}.get(t,b)
            mask = {"bad-mask":pack[:-1],"missing-mask":None}.get(t,pack)
            blank = {"wrong-blank":np.flipud(ref),"missing-blank":None}.get(t,ref)
            a = evaluate(frame,issued,mask,blank)
            assert fingerprint(image)==frame.source_sha256
            rows = []
            groups = {g["field"]:g for g in a.groups}
            for f in template.fields:
                expected = [i for i,o in enumerate(f.options) if (f.field_id,o.label) in truth]
                g = groups.get(f.field_id)
                if not g:
                    assert not groups and a.holds
                    decision = dict(state="QUALITY_HOLD",reasons=a.holds,value=None,position=None)
                else:
                    decision = asdict(g["decision"])
                assert decision["value"] is None
                assert (decision["position"] is not None)==(decision["state"]=="SINGLE_CANDIDATE")
                row = dict(field=f.field_id,kind=f.kind,intended=expected,**decision,raw=g["raw"] if g else None)
                if g and f.kind!="mcq":
                    row["registration"] = g["evidence"][0]["registration"]
                if g and n==3:
                    row["options"] = [{k:v for k,v in e.items() if k!="registration"} for e in g["evidence"]]
                rows.append(row)
            record = dict(**item,template=art.template_id,pdf=digest,source=frame.source_sha256,
                          canonical=frame.canonical_sha256,reference=fingerprint(ref),profile=a.profile,
                          holds=a.holds,quality=a.quality,groups=rows,dpi=dpi,
                          reader=[r.code for r in frame.read.reasons])
            if n==3 and style in WEAK and frame.canonical is not None and groups:
                # Paired *post-decision* evidence comparison. Blank never enters recognition.
                pair = change(origin,t,clean,template,split,other)
                oracle = read_test(reader,pair,b)[0].canonical if t else clean.canonical
                record["oracle"] = fingerprint(oracle)
                expected_ref = bank(art.template_id)[a.quality["optics"]["mode"]]
                observed = frame.canonical
                if any(v["accepted"] and any(v["proposed"]) for v in a.quality["local"].values()):
                    # Match exactly the decision coordinates. Do not re-fit to the oracle.
                    observed, oracle = observed.copy(), oracle.copy()
                    for v in a.quality["local"].values():
                        if v["accepted"]:
                            dx,dy = v["proposed"]
                            x,y,x1,y1 = v["bounds"]
                            for pixels in (observed,oracle):
                                pixels[y:y1,x:x1] = pixels[y+dy:y1+dy,x+dx:x1+dx].copy()
                    assert fingerprint(observed)==a.quality["aligned"]
                for row in rows:
                    for i in row["intended"]:
                        e = row["options"][i]
                        w = samples[row["field"],e["option"]].window
                        delta = cv2.subtract(oracle[w.roi],observed[w.roi])
                        signed = cv2.subtract(expected_ref[w.roi],observed[w.roi])
                        e["visibleTruth"] = int(delta[w.interior].sum())
                        e["trustedTruth"] = int(np.minimum(delta,signed)[w.interior & (signed>=16)].sum()) if e["effectiveReliable"] else 0
            if n==3 and (t or style in WEAK or style=="pair-01"):
                assert cv2.imwrite(str(folder/(stem+".png")), image)
            with (folder/(stem+".json")).open("x") as stream:
                json.dump(record,stream,separators=(",",":"),allow_nan=False)
            print(stem,Counter(g["state"] for g in rows),flush=True)


def run(split):
    plan = json.loads((OUT/"plan.json").read_bytes())
    assert plan==make_plan()
    lock = audit("final") if split in ("held-out","adversarial") else None
    folder = OUT/split
    folder.mkdir()
    (folder/"start.json").write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),lock=lock)))
    grouped = {}
    for item in plan[split]:
        grouped.setdefault((item["serial"],item["page"]),[]).append(item)
    chunks = [(split,v[i:i+8]) for v in grouped.values() for i in range(0,len(v),8)]
    with ProcessPoolExecutor(max_workers=3 if lock else 2) as pool:
        list(pool.map(run_chunk,chunks))
    if lock:
        assert audit("final")==lock
    assert len(list(folder.glob("0*.json")))==len(plan[split])
    print("complete",split,len(plan[split]),lock)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    for arg in sys.argv[1:]:
        if arg=="plan":
            with (OUT/"plan.json").open("x") as stream:
                json.dump(make_plan(),stream,indent=1)
        else:
            run(arg)
