"""Isolated measurement acceptance. No API, persistence or scoring. Run after freeze."""
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import sys

import cv2
import numpy as np
import pymupdf

from osm_reliability_fixtures import (OUT, PAIRS, SPLITS, TRANSFORMS, DEFECTS, STYLES,
    VERSION, inputs, setup, pattern, draw, raster, alter, point)
from freeze_osm_reliability import verify
from investigate_osm_glare import heatmap, zones
from src.reliable_omr.booklet.measurement import BLANKS, _samples
from src.reliable_omr.booklet.reader import BookletPageReader
from src.reliable_omr.booklet.registered import fingerprint
from src.reliable_omr.booklet.reliability import PROFILE, assess


def cases(split, template):
    yield "blank", ""
    if split == "held-out":
        for i in range(max(len(f.options) for f in template.fields)):
            yield f"single-{i}", ""
        if template.page_number == 3:
            for i, j in PAIRS:
                yield f"pair-{i}{j}", ""
        if template.page_number in (1, 3, 8, 14, 16):
            for style in STYLES:
                if style != "overlap":
                    yield style, ""
        for style in ("mixed", "double-partial", "strong-weak", "adjacent", "overlap"):
            yield style, ""
    elif split == "adversarial":
        for defect in DEFECTS:
            for style in ("blank", "thin" if defect=="stroke-glare" else "full"):
                yield style, defect
        for case in ("wrong-geometry", "wrong-artwork", "missing-mask", "bad-mask",
                     "wrong-blank", "missing-blank"):
            yield "full", case
    else:
        for style in ("single-0", "double-partial", "strong-weak", "mixed"):
            yield style, ""
    if template.page_number == 3 and split in ("held-out", "calibration"):
        for name in TRANSFORMS:
            for style in ("blank", "full"):
                yield style, name


def write_image(folder, name, img):
    if not cv2.imwrite(str(folder/f"{name}.png"), img):
        raise IOError(name)


def job(args):
    cv2.setNumThreads(1)
    split, b, n = args
    folder = OUT/split
    serial = b["bookletSerial"]
    reader = BookletPageReader()
    art, pack, path = setup(b)
    template = art.to_page_template(n)
    samples, _ = _samples(art, template, pack)
    ref = cv2.imread(str(OUT/"references"/f"{BLANKS[art.template_id][0]}-{n}.png"), 0)
    variant = split == "held-out"
    records = []
    with pymupdf.open(path) as pdf:
        src = raster(pdf, n)
        clean = reader.read_registered_page(src)
        for index, (case, stress) in enumerate(cases(split, template)):
            seed = [SPLITS[split][1], int(serial), n, index]
            rng = np.random.default_rng(seed)
            truth = pattern(template, case, rng)
            dpi = int(stress[:-3]) if stress.endswith("dpi") else 300
            original = raster(pdf, n, dpi) if stress.endswith("dpi") else src
            marked = draw(original, template, clean, truth, rng, variant=variant, scale=dpi/300) if truth else original
            challenge = stress in TRANSFORMS + DEFECTS and not stress.endswith("dpi")
            image = alter(marked, clean, template, stress, variant) if challenge else marked
            frame = clean if image is src else reader.read_registered_page(image)
            issued, mask, blank = b, pack, ref
            if stress == "wrong-geometry":
                issued = dict(b, geometryDigest="0"*64)
            elif stress == "wrong-artwork":
                issued = dict(b, artworkRevision="unapproved")
            elif stress == "missing-mask":
                mask = None
            elif stress == "bad-mask":
                mask = pack[:-1]
            elif stress == "wrong-blank":
                blank = np.flip(ref, axis=0)
            elif stress == "missing-blank":
                blank = None
            a = assess(frame, issued, mask, blank)
            stem = f"{serial}-p{n}-{case}" + ("-"+stress if stress else "")
            page = dict(id=stem, serial=serial, page=n, case=case, stress=stress, seed=seed,
                        dpi=dpi, source=frame.source_sha256, canonical=frame.canonical_sha256,
                        reference=fingerprint(ref), holds=a.holds, quality=a.quality, groups=[],
                        pdf=hashlib.sha256(path.read_bytes()).hexdigest(), measured=bool(a.groups),
                        labels=[dict(role=l.role, read=l.read, scores=l.glyph_scores, margins=l.glyph_margins)
                                for l in frame.read.labels])
            if frame.read.identity and frame.read.identity.page_number != n:
                raise AssertionError("identity mismatch")
            observations = {g["field"]: g for g in a.groups}
            for f in template.fields:
                fid = f.field_id
                intended = [i for i, o in enumerate(f.options) if (fid, o.label) in truth]
                g = observations.get(fid)
                row = dict(field=fid, kind=f.kind, intended=intended, value=None,
                           options=[o.label for o in f.options])
                if not g:
                    assert a.holds and not observations
                    row.update(state="QUALITY_HOLD", reasons=a.holds, position=None, evidence=[], raw=None)
                else:
                    row.update(asdict(g["decision"]), raw=g["raw"], legacy=g["originalCodes"], evidence=g["evidence"])
                    assert row["value"] is None and (row["position"] is None or row["state"]=="SINGLE_CANDIDATE")
                    for e in row["evidence"]:
                        key = (fid, e["option"])
                        e["style"] = truth.get(key)
                        if not stress and clean.canonical is not None and e["style"]:
                            # Paired oracle only after the blind decision. Never used for alignment or gating.
                            s = samples[key]
                            w = s.window
                            d = cv2.subtract(clean.canonical[w.roi], frame.canonical[w.roi])
                            e["truthInk"] = int(d[w.interior].sum())
                            e["truthGeometric"] = int(d[s.inner].sum())
                            trusted = cv2.subtract(ref[w.roi], frame.canonical[w.roi])
                            e["truthRetained"] = int(np.minimum(d, trusted)[w.interior & (trusted>=16)].sum()) if e["reliable"] else 0
                page["groups"].append(row)
            if n==3 and ((not stress and case in ("blank","single-0","mixed","strong-weak","double-partial","pair-01"))
                         or stress in DEFECTS or (stress in ("local-1","subpixel","jpeg") and case=="full")):
                write_image(folder, stem, image)
                if stress in DEFECTS:
                    registered = frame.canonical is not None
                    page["mapFrame"] = "canonical" if registered else "source"
                    page["heatmap"] = heatmap(folder, stem+"-heat",
                        frame.canonical if registered else image, zones(frame.canonical, samples) if registered else None)
                if stress in ("local-1", "subpixel", "group-glare", "label-glare", "stroke-glare", "missing-region"):
                    f = next(f for f in template.fields if f.kind=="mcq")
                    x, y = np.rint(point(clean, f.options[0])).astype(int)
                    crop = np.s_[y-48:y+48, x-60:x+330]
                    write_image(folder, stem+"-crop", np.vstack([marked[crop], image[crop]]))
            records.append(page)
    (folder/f"{serial}-{n}.json").write_text(json.dumps(records, separators=(",", ":")))
    print(split, serial, n, len(records), flush=True)
    return len(records)


def summarize(split):
    folder = OUT/split
    pages = [p for file in sorted(folder.glob("0*.json")) for p in json.loads(file.read_bytes())]
    counts = {}
    groups = []
    ink, zero = {}, Counter()
    for p in pages:
        name = p["case"].split("-")[0] if p["case"].startswith(("single-", "pair-")) else p["case"]
        if p["stress"]:
            name += "/"+p["stress"]
        c = counts.setdefault(name, Counter())
        c["pages"] += 1
        c["unavailable"] += int(not p["measured"])
        for g in p["groups"]:
            s, targets = g["state"], g["intended"]
            c["groups"] += 1
            c[s] += 1
            c["review"] += int(not s.endswith("_CANDIDATE"))
            c["falseBlank"] += int(bool(targets) and s=="BLANK_CANDIDATE")
            c["falseSingle"] += int(len(targets)!=1 and s=="SINGLE_CANDIDATE")
            c["wrongPosition"] += int(len(targets)==1 and s=="SINGLE_CANDIDATE" and g["position"]!=targets[0])
            c["correctSingle"] += int(targets==[g["position"]])
            c["options"] += len(g["options"])
            c["measured"] += len(g["evidence"])
            groups.append(dict(id=p["id"], case=p["case"], stress=p["stress"], serial=p["serial"], page=p["page"],
                               **{k:v for k,v in g.items() if k not in ("evidence","legacy","options")}))
            for e in g["evidence"]:
                if e.get("truthInk")==0:
                    zero[e["style"]] += 1
                if e.get("truthInk"):
                    ink.setdefault(e["style"], []).append([e["usablePct"]/100, e["truthGeometric"]/e["truthInk"],
                        e["truthRetained"]/e["truthInk"], e["truthInk"], int(e["reliable"])])
    stats = {}
    for key, values in ink.items():
        a = np.array(values)
        stats[key] = dict(n=len(a), reliable=int(a[:,4].sum()))
        for j, metric in enumerate(("area", "masked", "retained", "visible")):
            v = a[:, j]
            stats[key][metric] = [float(x) for x in (*np.percentile(v, [0, 1, 5, 50]), v.mean(), np.percentile(v, 95))]
    with (folder/"groups.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(groups[0]))
        writer.writeheader()
        writer.writerows(groups)
    summary = dict(split=split, generator=VERSION, profile=PROFILE, counts=counts, retention=stats,
                   zeroObservable=zero)
    gates = {}
    if split == "held-out":
        expected = set()
        for b in inputs(split):
            art, _, _ = setup(b)
            for f in art.layout["fields"]:
                for i in range(len(f["options"])):
                    expected.add((b["bookletSerial"], f["page"], f["fieldId"], i))
        def keys(p, g, i):
            return p["serial"], p["page"], g["field"], i
        blanks = [p for p in pages if p["case"]=="blank" and not p["stress"]]
        measured = {keys(p,g,i) for p in blanks for g in p["groups"] for i in range(len(g["evidence"]))}
        gates["B"] = (measured==expected and len(expected)==1002 and len(blanks)==35 and
                      counts["blank"]["BLANK_CANDIDATE"]==counts["blank"]["groups"]==152
                      and all(not p["holds"] for p in blanks))
        singles = {keys(p,g,i):g for p in pages if p["case"].startswith("single-")
                   for g in p["groups"] for i in g["intended"]}
        mcq = []
        for p in blanks:
            for g in p["groups"]:
                if g["kind"]!="mcq":
                    continue
                record = dict(serial=p["serial"], field=g["field"], blank=g["state"])
                for i, label in enumerate("ABCD"):
                    row = singles[keys(p,g,i)]
                    record[label] = "correct" if row["position"]==i else row["state"]
                for i, j in PAIRS:
                    match = [r for r in groups if r["case"]==f"pair-{i}{j}" and r["field"]==g["field"]
                             and r["serial"]==p["serial"]]
                    assert len(match)==1 and match[0]["intended"]==[i,j]
                    record["ABCD"[i]+"ABCD"[j]] = match[0]["state"]
                mcq.append(record)
        with (folder/"mcq.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(mcq[0]))
            writer.writeheader()
            writer.writerows(mcq)
        gates["F"] = (set(singles)==expected and len(mcq)==48 and
                      all(all(row[k]=="correct" for k in "ABCD") and
                          all(row["ABCD"[i]+"ABCD"[j]]=="MULTIPLE_MARKS" for i,j in PAIRS) for row in mcq)
                      and not any(c["wrongPosition"] or c["falseSingle"] for c in counts.values()))
        historical = json.loads((OUT/"outliers/regression.json").read_bytes())
        loss = historical["18"]["evidence"][1]
        gates["D"] = (not any(c["falseBlank"] for c in counts.values()) and set(STYLES)<=set(stats)
                      and (loss["geometric"],loss["observable"])==(1279,7183)
                      and (loss["retained"]>1279 or not historical["18"]["decision"]["state"].endswith("_CANDIDATE")))
        gates["E"] = all(counts[k]["review"]==counts[k]["groups"]==152
                         for k in ("double-partial", "strong-weak", "adjacent"))
        gates["E"] &= (historical["16"]["raw"]=="filled" and
                       historical["16"]["decision"]["state"]=="AMBIGUOUS_COMPETITOR")
        gates["stressComplete"] = all(counts[k+"/"+t]["pages"]==2 for k in ("blank","full") for t in TRANSFORMS)
    if split=="adversarial":
        severe = [p for p in pages if p["stress"] not in ("", "outside-glare")]
        gates["C"] = len(severe)==44 and all(
            all(g["state"] in ("QUALITY_HOLD", "INVALID_COMPETITOR") for g in p["groups"]
                if g["field"]=="mcq-01" or p["stress"] not in ("label-glare","group-glare","stroke-glare","missing-region"))
            for p in severe)
    summary["gates"] = gates
    (folder/"summary.json").write_text(json.dumps(summary, indent=1))
    print(split, gates, flush=True)
    return all(gates.values())


def main(split):
    lock = verify() if split in ("held-out", "adversarial") else None
    folder = OUT/split
    folder.mkdir()
    (folder/"start.json").write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), freeze=lock)))
    jobs = []
    for b in inputs(split):
        art, _, _ = setup(b)
        ns = sorted({f["page"] for f in art.layout["fields"]}) if split=="held-out" else (
            [3] if split=="adversarial" else [1,3,8,next(f["page"] for f in art.layout["fields"] if f["kind"]=="longNumber")])
        jobs.extend((split,b,n) for n in ns)
    jobs.sort(key=lambda x: x[2]!=3)
    with ProcessPoolExecutor(max_workers=4) as pool:
        print(sum(pool.map(job, jobs)), "page cases")
    if lock and verify()!=lock:
        raise RuntimeError("changed during evaluation")
    if not summarize(split):
        raise SystemExit(1)


if __name__ == "__main__":
    main(sys.argv[1])
