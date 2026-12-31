"""Opt-in TEST_ONLY p3 reference transfer and integer regional sampling; never routed."""
from dataclasses import replace
from functools import lru_cache
from types import MappingProxyType
import hashlib
import json

import cv2
import numpy as np

from osm_b3_bank import BANK, MODES
from src.reliable_omr.booklet import reliability as rel
from src.reliable_omr.booklet.fields import _observe_fields
from src.reliable_omr.booklet.measurement import BLANKS, _samples, _check_evidence, measure_registered
from src.reliable_omr.booklet.registered import fingerprint
from src.reliable_omr.types import BubbleStatus

PROFILE = "osm-print-transfer@2.3.0"
PIN = "5266aa8893c5371b8b7dceed043bc77adc84f81f908af46d66e1110b194223d5"


@lru_cache(maxsize=2)
def bank(code):
    raw = (BANK/"pins.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("calibration_binding")
    records = json.loads(raw)
    result = {}
    for mode in MODES:
        serial, digest = BLANKS[code]
        key = f"{serial}-{mode}"
        rec = records[key]
        img = cv2.imread(str(BANK/(key+".png")), 0)
        if (img is None or rec["pdf"] != digest or rec["template"] != code or
                rec["mode"] != mode or rec["canonical"] != fingerprint(img)):
            raise ValueError("calibration_binding")
        result[mode] = np.frombuffer(img.tobytes(), np.uint8).reshape(img.shape)
    return MappingProxyType(result)


def match_print(gray, code):
    # Fixed printed instructions, far above the MCQ grid and left of writable boxes.
    fit = np.s_[530:760, 290:1260]
    control = np.s_[780:925, 290:1260]
    choices = bank(code)
    errors = {name: float(cv2.absdiff(gray[fit], img[fit]).mean()) for name,img in choices.items()}
    name = min(errors, key=errors.get)
    witness = float(cv2.absdiff(gray[control], choices[name][control]).mean())
    ok = max(witness, errors[name]) <= .10 and sorted(errors.values())[1] > .10
    return choices[name], dict(mode=name, fit=errors, check=witness, supported=ok)


def shift(ref, gray, xy):
    x,y = xy
    patch = ref[y-14:y+15, x-14:x+15]
    if patch.std() < 15:
        return [0.,0.,-1.]
    def peak(img):
        search = img[y-18:y+19,x-18:x+19]
        c = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, (i,j) = cv2.minMaxLoc(c)
        if min(i,j,8-i,8-j) == 0:
            return np.array([i,j]), -1.
        def sub(a,b,d):
            return float(.5*(d-a)/max(2*b-a-d,1e-8))
        return np.array([i+sub(*c[j,i-1:i+2]), j+sub(*c[j-1:j+2,i])]), score
    a,_ = peak(ref)
    b,c = peak(gray)
    return [*map(float,b-a), c]


def refine(gray, ref, template, samples):
    """Only page 3. Fit on A-D headings; check the separate row numerals, never bubbles."""
    if template.page_number != 3:
        raise ValueError("objective_only")
    mcqs = [f for f in template.fields if f.kind=="mcq"]
    aligned = gray.copy()
    records = {}
    blocked = np.zeros_like(gray, dtype=bool)
    for s in samples.values():
        blocked[s.window.roi] = True
    for start in range(0,24,6):
        stack = mcqs[start:start+6]
        x,y = np.rint(stack[0].options[0].center_px).astype(int).tolist()
        pitch = round(stack[1].options[0].center_px[1]-stack[0].options[0].center_px[1])
        fit = [(round(o.center_px[0]), y-pitch) for o in stack[0].options]
        check = [(x-pitch, round(f.options[0].center_px[1])) for f in stack]
        if any(blocked[v-20:v+21,u-20:u+21].any() for u,v in fit+check):
            raise ValueError("unsafe_landmark")
        estimates = np.array([shift(ref,gray,p) for p in fit])
        validation = np.array([shift(ref,gray,p) for p in check])
        offset = np.rint(np.median(estimates[:,:2],axis=0)).astype(int)
        observed = np.vstack([estimates,validation])
        residual = np.linalg.norm(observed[:,:2]-offset,axis=1)
        confidence = float(observed[:,2].min())
        valid = bool(confidence >= .98 and residual.max() <= .20 and np.abs(offset).max() <= 2)
        dx,dy = offset.tolist()
        # Integer index translation of a disjoint band. No second interpolation.
        left,right = x-pitch-32, fit[-1][0]+45
        top,bottom = y-pitch-32, check[-1][1]+45
        if valid and (dx or dy):
            aligned[top:bottom,left:right] = gray[top+dy:bottom+dy,left+dx:right+dx]
        records[start] = dict(fit=fit, check=check, fitXYC=estimates.tolist(),
                              independentXYC=validation.tolist(), proposed=[dx,dy], accepted=valid,
                              maxPx=float(residual.max()), minCorrelation=confidence, uncertain=not valid,
                              bounds=[left,top,right,bottom])
    return aligned, records


def evaluate(frame, issued, pack, blank):
    """Raw binding and thresholds remain authoritative. Never infer optics from a response."""
    base = measure_registered(frame,issued,pack)
    if base.page is None:
        return rel.Assessment(base.holds, profile=PROFILE)
    if base.page.page_number != 3:
        return rel.assess(frame,issued,pack,blank)
    code = issued["templateCode"]
    art = rel.load_geometry(code, expected_revision=issued["geometryRevision"])
    template = art.to_page_template(3)
    gray = frame.canonical
    try:
        native = rel.reference(art,3,blank)
        ref, optical = match_print(gray,code)
        samples, profile = _samples(art,template,pack)
        aligned, local = refine(gray,ref,template,samples)
    except (OSError,ValueError,KeyError) as exc:
        return rel.Assessment((str(exc),), profile=PROFILE)
    # Preserve all membership bits; transfer only the independently pinned print intensities.
    measured = {k:replace(s,blank_excluded=ref[s.window.roi][s.excluded]) for k,s in samples.items()}
    stats = {k:s.evidence(aligned) for k,s in measured.items()}
    invalid = {k:v for k,e in stats.items() if (v:=_check_evidence(e))}
    page = _observe_fields(aligned,frame.read,template,profile,measured,invalid)
    quality = rel.page_quality(aligned,ref,replace(base,page=page),profile)
    quality["inputMetrics"] = base.page.quality.metrics
    quality["inputIssues"] = [issue.code for issue in base.page.quality.issues]
    holds = [*quality["holds"], *(r.code for r in frame.read.reasons)]
    holds.extend(c for c in quality["inputIssues"] if c != "excessive_glare" and c not in holds)
    if "excessive_glare" in quality["inputIssues"] and "excessive_glare" not in quality["legacy"]:
        holds.append("input_glare_unexplained")
    if not optical["supported"]:
        holds.append("unverified_print_transfer")
    quality.update(optics=optical, local=local, reference=fingerprint(ref), aligned=fingerprint(aligned))
    groups = []
    for original, obs in zip(base.page.observations,page.observations,strict=True):
        if any(o.value is not None or "geometry_smoke_only" not in o.review_codes for o in (original,obs)):
            raise RuntimeError("missing synthetic guard")
        field,raw = obs.field,obs.raw
        if field.kind=="mcq":
            index = int(field.field_id[-2:])-1
            reg = local[index//6*6]
        else:
            # No local fit for the identity-digit grid. Independently check printed headings.
            pts = [(x,y) for x,y in ((1630,515),(1740,515),(2010,515),(2110,515))]
            shifts = [shift(ref,gray,p) for p in pts]
            err = max(float(np.hypot(a,b)) for a,b,_ in shifts)
            score = min(c for _,_,c in shifts)
            reg = dict(points=pts,maxPx=err,minCorrelation=score,uncertain=err>.20 or score<.98)
        evidence = []
        for opt,item in zip(field.options,raw.bubbles,strict=True):
            k = field.field_id,opt.label
            sample = measured[k]
            w = sample.window
            e = rel.option_evidence(aligned,ref,sample,stats[k],reg)
            e.update(option=opt.label,raw=item.status.value,fill=item.features.fill_score,
                     nativeDelta=int(cv2.subtract(native[w.roi],gray[w.roi])[w.interior].sum()),
                     nativeProtected=base.evidence[k]["protectedDarkenedPx"])
            if item.status == BubbleStatus.INVALID:
                e.update(reliable=False,retained=0,uncertain=e["observable"])
                e["reasons"] += tuple(r.code for r in item.review_reasons)
            e["effectiveReliable"] = e["reliable"] and not holds
            evidence.append(e)
        decision = rel.decide(raw,evidence,holds)
        groups.append(dict(field=field.field_id, kind=field.kind, raw=raw.status.value,
                           originalCodes=original.review_codes,decision=decision,evidence=evidence))
    return rel.Assessment(tuple(holds),quality,tuple(groups),PROFILE)
