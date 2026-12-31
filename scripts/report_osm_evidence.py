"""Reporting only: separate denominators, null enforcement, adversarial and stress tables."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"artifacts/osm/phase-2b2"
DOC = ROOT/"docs/osm"


def pages(split):
    for file in sorted((OUT/split).glob("0*.json")):
        yield from json.loads(file.read_bytes())


def audit(split):
    counts = defaultdict(Counter)
    stress = defaultdict(list)
    quality, risks, witness = [], [], []
    for p in pages(split):
        case, t = p["case"], p["stress"]
        if p["page"]==3 and (not t or split=="adversarial"):
            quality.append({k:p[k] for k in ("id","measured","holds","quality")})
        for g in p["groups"]:
            state, targets = g["state"], g["intended"]
            review = not state.endswith("_CANDIDATE")
            assert g["value"] is None
            assert (g["position"] is not None)==(state=="SINGLE_CANDIDATE")
            if state=="SINGLE_CANDIDATE":
                assert g["raw"]=="filled" and not p["holds"] and all(
                    e["raw"]=="empty" and e["signal"]=="quiet" and e["effectiveReliable"]
                    for i,e in enumerate(g["evidence"]) if i!=g["position"])
            if state=="BLANK_CANDIDATE":
                assert g["raw"]=="empty" and not p["holds"] and all(
                    e["raw"]=="empty" and e["signal"]=="quiet" and e["effectiveReliable"] for e in g["evidence"])
            category = case
            if case.startswith(("single-", "pair-")):
                category = case.split("-")[0] if targets else "padding-blank"
            if t:
                category = t+"/"+case
            key = category, g["kind"]=="mcq"
            for counter in (counts[category],counts["ALL"], counts["MCQ"] if key[1] else counts["non-MCQ"]):
                counter["groups"]+=1
                counter["measured"]+=int(bool(g["evidence"]))
                counter["options"]+=len(g["options"])
                counter["available"]+=len(g["evidence"])
                counter["marked"]+=int(bool(targets))
                counter["accepted"]+=int(not review)
                counter["review"]+=int(review)
                counter["correctSingle"]+=int(targets==[g["position"]])
                counter["wrongPosition"]+=int(len(targets)==1 and g["position"] is not None and targets!=[g["position"]])
                counter["falseSingle"]+=int(len(targets)!=1 and g["position"] is not None)
                counter["falseBlank"]+=int(bool(targets) and state=="BLANK_CANDIDATE")
                counter["rawFilled"]+=int(g["raw"]=="filled")
                counter["multiple"]+=int(state=="MULTIPLE_MARKS")
                counter["ambiguous"]+=int(state=="AMBIGUOUS_COMPETITOR")
                counter["blank"]+=int(state=="BLANK_CANDIDATE")
                counter["invalid"]+=int(state=="INVALID_COMPETITOR")
                counter["insufficient"]+=int(state=="INSUFFICIENT_OBSERVABLE_EVIDENCE")
                counter["qualityHold"]+=int(state=="QUALITY_HOLD")
            if t:
                first = g["evidence"][0] if g["evidence"] else None
                stress[t].append(dict(id=p["id"], case=case, field=g["field"], state=state,
                                     reasons=g["reasons"], displacement=first["registration"]["maxPx"] if first else None,
                                     localLoss=first["ringLoss"] if first else None))
            if (targets and state=="BLANK_CANDIDATE" or g["position"] is not None and
                (targets!=[g["position"]] or case in ("partial","erasure","tick","thin","cross","offcentre","overlap","stray"))):
                risks.append(dict(id=p["id"], field=g["field"], state=state, intended=targets))
            if case=="blank" and not t and g["evidence"]:
                witness.append(g["evidence"][0]["registration"])
    result = dict(counts=counts, risks=risks, quality=quality,
                  maxCleanPx=max((r["maxPx"] for r in witness),default=None),
                  minCleanCorrelation=min((r["minCorrelation"] for r in witness),default=None))
    (OUT/split/"recount.json").write_text(json.dumps(result, indent=1))
    with (OUT/split/"conditions.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=["case",*counts["ALL"]])
        w.writeheader()
        for k,c in counts.items():
            w.writerow(dict(case=k,**c))
    (OUT/split/"stress.json").write_text(json.dumps(stress, indent=1))
    return result, stress


def rate(v, n):
    return f"{100*v/n:.2f}%"


def matrix(result, split):
    lines = ["| Condition | Groups | Available | Candidates | Coverage | Review | Review rate | Correct single | Wrong position | False blank | False single | Multiple |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,c in result["counts"].items():
        n = c["groups"]
        lines.append(f'| {k} | {n} | {c["measured"]} | {c["accepted"]} | {rate(c["accepted"],n)} | {c["review"]} | {rate(c["review"],n)} | {c["correctSingle"]} | {c["wrongPosition"]} | {c["falseBlank"]} | {c["falseSingle"]} | {c["multiple"]} |')
    (OUT/split/"rates.md").write_text("\n".join(lines),encoding="utf8")


def distributions(summary):
    lines = ["| Mark | n | Locally usable | Channel | Min | p01 | p05 | Median | Mean | p95 |",
             "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for k,d in sorted(summary["retention"].items()):
        for m in ("area","masked","retained"):
            lines.append(f'| {k} | {d["n"]} | {d["reliable"]} | {m} | '+
                         " | ".join(f"{v*100:.2f}%" for v in d[m])+" |")
    (OUT/"held-out/retention.md").write_text("\n".join(lines))


def registration(stress):
    table = ["| Perturbation | Blank review / 68 | Marked review / 68 | mcq-01 reviewed / 4 | Median / max witness px | Worst ring loss |",
             "|---|---:|---:|---:|---:|---:|"]
    for k,rows in stress.items():
        def held(r):
            return not r["state"].endswith("_CANDIDATE")
        cols = [sum(held(r) for r in rows if r["case"]==case) for case in ("blank","full")]
        focus = sum(held(r) for r in rows if r["field"]=="mcq-01")
        disp = [r["displacement"] for r in rows if r["displacement"] is not None]
        loss = [r["localLoss"] for r in rows if r["localLoss"] is not None]
        span = f"{np.median(disp):.3f} / {max(disp):.3f}" if disp else "unavailable"
        table.append(f'| {k} | {cols[0]} | {cols[1]} | {focus} | {span} | {max(loss):.2f} |' if loss else
                     f'| {k} | {cols[0]} | {cols[1]} | {focus} | {span} | unavailable |')
    (OUT/"held-out/tolerance.md").write_text("\n".join(table))


def objective():
    rows = list(csv.DictReader((OUT/"held-out/mcq.csv").open()))
    assert len(rows)==len({(r["serial"],r["field"]) for r in rows})==48
    table = ["| Serial | Group | Empty | A | B | C | D | AB | AC | AD | BC | BD | CD |", "|---"*13+"|"]
    for row in rows:
        values = [{"BLANK_CANDIDATE":"B0","correct":"✓","MULTIPLE_MARKS":"M"}.get(v,v) for v in row.values()]
        table.append("| "+" | ".join(values)+" |")
    (OUT/"held-out/objective.md").write_text("\n".join(table),encoding="utf8")


if __name__=="__main__":
    import sys
    for split in sys.argv[1:]:
        summary = json.loads((OUT/split/"summary.json").read_bytes())
        result, stress = audit(split)
        matrix(result,split)
        print(split, summary["gates"], result["counts"]["ALL"], result["risks"][:4])
        if split=="held-out":
            distributions(summary)
            registration(stress)
            objective()
