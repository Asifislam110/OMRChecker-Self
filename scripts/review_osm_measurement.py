"""Package only synthetic digital review evidence. Offline HTML, no scripts or CDNs."""
import csv
import hashlib
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/osm/phase-2b1"
DATA = OUT / "held-out"
REVIEW = OUT / "review"
LABELS = {"mcq":"A–D", "examPart":"Exam part", "shift":"Shift", "session":"Session",
          "rollDigit":"Roll digit", "paperCodeDigit":"Paper code", "examinerDigit":"Examiner digit",
          "romanTag":"Roman numeral", "longPart":"Long part", "longNumber":"Question number"}


def summarize(rows, results):
    by_case = {}
    for case in dict.fromkeys(p["case"] for p in results["pages"]):
        options = [r for r in rows if r["case"] == case]
        groups = [g for g in results["groups"] if g["case"] == case]
        pages = [p for p in results["pages"] if p["case"] == case]
        def total(key):
            return sum(int(r[key]) for r in options)
        def average(key):
            return round(mean(float(r[key]) for r in options), 5) if options else None
        by_case[case] = dict(
            pages=len(pages), measuredPages=sum(p["measured"] for p in pages),
            pageHolds=dict(Counter(h for p in pages for h in p["holds"])),
            options=len(options), groups=len(groups), heldGroups=sum(bool(g["holds"]) for g in groups),
            invalidGroups=sum(g["invalid"] for g in groups),
            groupHolds=dict(Counter(h for g in groups for h in g["holds"])),
            oldFalse=sum(g["oldFalse"] for g in groups) if groups and "oldFalse" in groups[0] else None,
            newFalse=sum(g["newFalse"] for g in groups) if groups and "newFalse" in groups[0] else None,
            oldMean=average("oldFill"), newMean=average("newFill"),
            oldInner=sum(int(r["oldInnerInkPx"])>0 for r in options),
            newInner=sum(int(r["innerInkPx"])>0 for r in options),
            oldBG=sum(int(r["oldBackgroundInkPx"])>0 for r in options),
            newBG=sum(int(r["backgroundInkPx"])>0 for r in options),
            added=total("addedInk"), kept=total("keptInk"), footprint=total("footprintInk"),
            changed=sum(int(r["addedInk"])>0 for r in options),
            lost=sum(int(r["addedInk"])>0 and not int(r["keptInk"]) for r in options),
            retainedPct=round(100*total("keptInk")/total("addedInk"),2) if total("addedInk") else None,
            footprintPct=round(100*total("keptInk")/total("footprintInk"),2) if total("footprintInk") else None)
    blank = [r for r in rows if r["case"] == "blank"]
    def describe(batch):
        return dict(options=len(batch), groups=len({(r["serial"],r["field"]) for r in batch}),
                    minPx=min(int(r["usablePx"]) for r in batch),
                    minPct=min(float(r["usablePct"]) for r in batch),
                    avgPct=round(mean(float(r["usablePct"]) for r in batch), 3),
                    minBG=min(int(r["backgroundPx"]) for r in batch),
                    maxBG=max(int(r["backgroundPx"]) for r in batch),
                    oldBG=sum(int(r["oldBackgroundInkPx"])>0 for r in batch),
                    newBG=sum(int(r["backgroundInkPx"])>0 for r in batch))
    return dict(cases=by_case, blank=describe(blank),
                **{key:{k:describe([r for r in blank if r[key]==k]) for k in sorted({r[key] for r in blank})}
                   for key in ("kind","shape","serial")})


def package():
    REVIEW.mkdir(exist_ok=True)
    with (DATA/"options.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    results = json.loads((DATA/"validation.json").read_bytes())
    report = summarize(rows, results)
    report["cleanNoHoldGate"] = "FAIL" if report["cases"]["blank"]["heldGroups"] else "PASS"
    report["physical"] = "NOT_VERIFIED"
    (REVIEW/"summary.json").write_text(json.dumps(report, indent=2))
    shutil.copy2(OUT/"audit.json", REVIEW)
    for name in ("options.csv", "validation.json"):
        shutil.copy2(DATA/name, REVIEW)
        shutil.copy2(OUT/"development"/name, REVIEW/("dev-"+name))
    images = REVIEW/"images"
    images.mkdir(exist_ok=True)
    html = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>OSM · Digital measurement review</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f7;color:#153047;font:16px/1.55 system-ui,sans-serif}
main,header>div{max-width:1140px;margin:auto;padding:32px 24px}header{background:#102e41;color:white}
h1{font:normal clamp(30px,5vw,52px)/1.12 Georgia;margin:12px 0}h2{margin:40px 0 8px;font:normal 30px Georgia}
a{color:#006769}header a{color:#bcebdc;margin-right:16px}small,b{font-weight:650;letter-spacing:.035em}
.stats,.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,310px),1fr));gap:16px}
article,.scroll{border:1px solid #dbe2e5;border-radius:12px;background:white;padding:16px}
.stats b{display:block;font-size:30px}article p{margin:5px 0 12px;color:#466070;font-size:14px}
.scroll{overflow:auto}table{border-collapse:collapse;font-size:14px;width:100%;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:8px;white-space:nowrap;border-bottom:1px solid #ddd}td:first-child,th:first-child{text-align:left}
.trip{display:flex;gap:5px}.trip img{width:32%;border:1px solid #e4e6e9;object-fit:contain;image-rendering:pixelated}
.pages{display:flex;flex-wrap:wrap;gap:12px}.pages img{width:110px;display:block}summary{cursor:pointer;padding:12px 0}
aside{border-left:4px solid #b36111;background:#fff7ed;padding:16px 20px;margin:18px 0}
</style><header><div><small>OSM / PHASE 2B.1 &nbsp; · &nbsp; TEST ONLY &nbsp; · &nbsp; GEOMETRY 2.1.0</small>
<h1>What remains after excluding print?</h1>
<p>Registered digital blanks and synthetic ink · Mathematics 34 / Science 26</p>
<nav><a href="#labels">Labels</a><a href="#ink">Synthetic ink</a><a href="#holds">Holds</a><a href="#pages">Originals</a><a href="#data">Data</a></nav></div></header><main>''']
    clean = report["cases"]["blank"]
    html.append(f'''<div class="stats"><article><b>{clean["options"]:,} / {clean["groups"]}</b>Unique options / field groups</article>
<article><b>{clean["newFalse"]} / {clean["groups"]}</b>Clean blank groups resolved as filled</article>
<article><b>{report["blank"]["minPct"]:.2f}%</b>Least inner area kept · {report["blank"]["minPx"]} px</article></div>
<aside><b>Quality gate: {report["cleanNoHoldGate"]}.</b> {clean["heldGroups"]} clean groups held for glare. These are diagnostic measurements, not answers. Zero false fills cannot establish handwriting recognition.
The second serial of each layout shares the same master as the development print. Physical accuracy: <b>NOT_VERIFIED</b>.</aside>
<h2 id="labels">01 &nbsp; Printed labels and outlines</h2>
<p>Each triptych shows the registered crop, the exclusion alone (white), then the overlay.
<b style="color:#14794f">Green</b> = usable inner pixels · <b style="color:#bd492c">coral</b> = excluded print · <b style="color:#135ca0">blue</b> = local background · gray = outline band.
Cells are enlarged without smoothing. Labels name the field family, not a student selection.</p>''')
    def image(name):
        shutil.copy2(DATA/"images"/name, images/name)
        return f'<img alt="{name[:-4]}" src="images/{name}">'
    def card(prefix, kind, case):
        stem = f"{prefix}-{kind}-{case}"
        if not (DATA/"images"/f"{stem}-raw.png").exists():
            raise ValueError(stem)
        pictures = "".join(image(f"{stem}-{end}.png") for end in ("raw","mask","overlay"))
        family = "Mathematics" if prefix == 34 else "Science"
        desc = report["kind"][kind]
        note = f'{desc["options"]} across both layouts · min {desc["minPct"]:.2f}% kept' if case=="blank" else case
        html.append(f'<article><b>{family} / {LABELS[kind]}</b><p>{note}</p><div class="trip">{pictures}</div></article>')
    for prefix in (34,26):
        html.append('<h3>'+("Mathematics" if prefix==34 else "Science")+'</h3><div class="grid">')
        for kind in LABELS:
            if kind != "longPart" or prefix == 34:
                card(prefix, kind, "blank")
        html.append("</div>")
    html.append('''<h2 id="ink">02 &nbsp; Synthetic ink</h2><p>Strokes are added to source rasters and re-registered. The mask never follows the stroke.
Retention is summed positive grayscale change kept / change inside the full inner ellipse. It is not writer accuracy.
Ink on already black pixels is unobservable. Thin strokes can lose much more than solid fills.</p><div class="grid">''')
    for case in ("full","light","partial","off-centre","tick","cross","erasure","over-label","stray"):
        for kind, prefix in (("mcq",34),("romanTag",26)):
            card(prefix, kind, case)
    html.append('''</div><h2 id="holds">03 &nbsp; Quality holds and stress tests</h2>
<p>Adjacent ink reaches a competitor’s paper band. Even a clear mark elsewhere cannot release that group.
Offset and blur are stress examples; not every distorted group triggers a hold. Missing registrations are page holds, never blanks.</p><div class="grid">''')
    for case in ("adjacent", "offset", "blur"):
        card(34, "mcq", case)
        card(26, "mcq" if case == "blur" else "romanTag", case)
    html.append('</div><h3>Where evidence is lost</h3><p>Replay of the exact held-out source hashes. A thin stroke on a long-part label retains just 17.81% of visible inner ink. Two partial marks in one group give unequal diagnostic responses; only the universal synthetic restriction prevents release there. No answer is shown.</p><div class="grid">')
    for stem, note in [("loss", "Over-label stroke · 17.81% retained"),
                       ("partial-1", "Partial stroke · same group, first crop"),
                       ("partial-2", "Partial stroke · same group, second crop")]:
        pictures = ""
        for end in ("raw","mask","overlay"):
            name = f"{stem}-{end}.png"
            shutil.copy2(OUT/"probes"/name, images/name)
            pictures += f'<img alt="{name[:-4]}" src="images/{name}">'
        html.append(f'<article><b>{note}</b><div class="trip">{pictures}</div></article>')
    html.append('</div><h3>Why both objective pages are held</h3><p>The existing page-quality check flags bright pixels near dense print (orange). The 15% review limit is unchanged. These are digital pages, not proof of scanner glare. The hold applies even when the local bubble windows are clean.</p><div class="grid">')
    for layout in results["layouts"]:
        name = f'glare-{layout["serial"]}.png'
        shutil.copy2(OUT/name, images/name)
        html.append(f'<article><b>{layout["template"]}</b><img alt="Glare diagnostic" style="width:100%" src="images/{name}"></article>')
    html.append('''</div><p>Diagnostic fill means compare the original circular method with the masked method.
Group holds include uncertainty and multiple marks, excluding the universal synthetic-only restriction.
Invalid is a subset. Blank positives are measured before the universal restriction. Dashes mean not applicable.</p>
<div class="scroll"><table><tr><th>Case</th><th>Pages measured</th><th>Options</th><th>Groups</th><th>Held</th><th>Invalid</th><th>Old mean</th><th>New mean</th><th>Ink kept</th><th>Blank positives<br>old → new</th></tr>''')
    for name, r in report["cases"].items():
        ratio = f'{r["retainedPct"]}%' if r["retainedPct"] is not None else "—"
        fp = f'{r["oldFalse"]} → {r["newFalse"]}' if r["newFalse"] is not None else "—"
        cells = [name, f'{r["measuredPages"]}/{r["pages"]}', r["options"], r["groups"], r["heldGroups"],
                 r["invalidGroups"], r["oldMean"], r["newMean"], ratio, fp]
        html.append("<tr>"+"".join(f"<td>{v if v is not None else '—'}</td>" for v in cells)+"</tr>")
    html.append('''</table></div><h2 id="pages">04 &nbsp; Original blank rasters</h2><p>Open a thumbnail at source resolution. No registration or overlay applied.</p><div class="pages">''')
    for path in sorted((DATA/"images").glob("*-page-*.png")):
        html.append(f'<a href="images/{path.name}">{image(path.name)}{path.stem}</a>')
    html.append('''</div><h2 id="data">05 &nbsp; Machine-readable evidence</h2>
<p>Held-out seed 291203 with serial substreams. Development seed 21017. The group and page records are separate from per-option measurements.</p>''')
    for name in ("summary.json", "audit.json", "validation.json", "options.csv", "dev-validation.json", "dev-options.csv"):
        html.append(f'<a href="{name}">{name}</a> &nbsp; ')
    html.append("<p>Offline review · No network dependencies · No scoring or live processing</p></main></html>")
    (REVIEW/"index.html").write_text("\n".join(html), encoding="utf-8")
    target = OUT/"OSM_Phase_2B1_Visual_Review.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(REVIEW.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(REVIEW).as_posix())
    print(target, hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    package()

