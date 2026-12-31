"""Create a portable, network-free engineering review, not a service or result export."""
import csv
import hashlib
from html import escape
import json
from pathlib import Path
import shutil
import zipfile

from bs4 import BeautifulSoup
import cv2
from markdown_it import MarkdownIt

BASE = Path(__file__).resolve().parents[2]
DOC = BASE/"docs/osm"
OUT = BASE/"artifacts/osm/phase-2b2"
DEST = OUT/"review"
ZIP = OUT/"OSM_Phase_2B2_Review.zip"
CHAPTERS = ["PHASE_2B2_RESULTS", "GLARE_ROOT_CAUSE", "QUALITY_PROFILE_GUIDE",
            "HANDWRITING_PRESERVATION", "AMBIGUITY_DECISION_MATRIX", "REGISTRATION_TOLERANCE_MATRIX",
            "SYNTHETIC_ACCURACY_MATRIX", "PHASE_2B2_INDEPENDENT_REVIEW", "PHASE_2C_READINESS"]
TITLES = ["Verdicts", "Glare", "Quality", "Handwriting", "Competitors", "Registration",
          "Validation", "Independent review", "Readiness"]
HTML = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';img-src 'self' file:;style-src 'unsafe-inline'">
<title>OSM 2B.2 · Measurement review</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eef2f4;color:#16283b;font:16px/1.58 system-ui,sans-serif}
main{max-width:1190px;padding:22px;margin:auto}header{background:#102941;color:#fff;padding:36px 5%;border-radius:16px}
header b{color:#83e4cd;letter-spacing:2px;font-size:13px}header h1{font-size:clamp(26px,4vw,46px);line-height:1.12;margin:16px 0}
header p{color:#c4d5e6;margin:8px 0}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:22px 0}
.cards div{background:#fff;padding:18px;border-left:4px solid #0a8076;border-radius:6px}.cards strong{display:block;font-size:25px}
section,details{background:white;border:1px solid #d6dfe6;border-radius:12px;margin:15px 0;padding:22px;overflow-wrap:anywhere}
summary{cursor:pointer;font-weight:700;font-size:20px;color:#113e62}h1,h2,h3{line-height:1.25}h2{margin-top:26px}
nav{display:flex;flex-wrap:wrap;gap:12px}a{color:#075d87;text-underline-offset:3px}nav a{font-weight:600}
.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,220px),1fr));gap:15px}
figure{margin:0;border:1px solid #d4dee6;border-radius:8px;overflow:hidden;background:#f3f6f8}
img{width:100%;display:block;object-fit:contain;max-height:390px}.pixels img{image-rendering:pixelated;height:140px}
figcaption{padding:10px;font-size:14px}.scroll{overflow-x:auto}table{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px;width:100%}
th,td{padding:7px 9px;border-bottom:1px solid #dfe5e9;text-align:left;white-space:nowrap}th{background:#123d58;color:white}
td:last-child{white-space:normal;min-width:65px}tr:nth-child(even){background:#f5f8fa}pre{overflow:auto;background:#f3f6f7;padding:12px}
code{white-space:pre-wrap}strong{color:#084e4b}.notes{padding:12px 16px;background:#fff0d5;border-radius:8px}
@media(max-width:600px){main{padding:10px}details,section{padding:14px}body{font-size:15px}header{padding:23px}}
</style><main id="top"><header><b>OSM / 02B.2 &nbsp; · &nbsp; TEST ONLY</b>
<h1>Measurement reliability review</h1>
<p>Mathematics 34 · Science 26 &nbsp; / &nbsp; Digital fixtures only &nbsp; / &nbsp; 30 December 2026</p>
<p>Phase 2C and School 11 on hold. No production approval or physical accuracy estimate.</p></header>"""


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def copy(file, name):
    target = DEST/name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(file, target)


def collect():
    for d in ("held-out","adversarial","development","calibration","outliers","controls","heatmaps",
              "prints","references","replay/held-out","replay/probes","independent"):
        for file in (OUT/d).iterdir():
            if file.is_file() and file.suffix in (".png",".json",".csv",".pdf",".py"):
                copy(file,file.relative_to(OUT))
    for pattern in ("*.log", "*status.txt", "regressions.json","calibration.json", "geometry.json","freeze.json",
                    "historical.csv", "replay/*.log","replay/audit.json","dotnet/*.log","original/parity.log",
                    "angular.ps1", "dotnet/sql.ps1", "dotnet/documents.ps1", "dotnet/http.ps1"):
        for file in OUT.glob(pattern):
            copy(file,file.relative_to(OUT))
    for f in ("held.log","frozen.csv","audit.json","held-out/options.csv","held-out/validation.json"):
        copy(OUT.parent/"phase-2b1"/f, "history/"+f)
    for file in (BASE/"OMRChecker-Self/src/reliable_omr/booklet/layouts/digital-v1").glob("*.mask"):
        copy(file, "bindings/"+file.name)
    copy(DOC/"geometry/OSM_GEOMETRY_v2.json","bindings/geometry.json")
    copy(BASE/"OMRChecker-Self/src/reliable_omr/booklet/layouts/reliability-v2.json","bindings/pins.json")


def gallery(images, small=False):
    parts = ['<div class="gallery'+(' pixels' if small else '')+'">']
    for name, label in images:
        path = DEST/name
        assert path.is_file(), path
        src = name
        if not small:
            src = "preview/"+name.replace("/","-")
            target = DEST/src
            target.parent.mkdir(exist_ok=True)
            img = cv2.imread(str(path))
            scale = min(1., 550/max(img.shape[:2]))
            assert cv2.imwrite(str(target), cv2.resize(img,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA))
        parts.append(f'<figure><a href="{name}"><img src="{src}" alt="{escape(label)}"></a><figcaption>{escape(label)}</figcaption></figure>')
    return "".join(parts)+"</div>"


def chapter(name):
    source = DOC/("OSM_"+name+".md")
    renderer = MarkdownIt("commonmark", {"html":False}).enable("table")
    doc = BeautifulSoup(renderer.render(source.read_text(encoding="utf-8-sig")), "html.parser")
    for a in doc.select("a[href]"):
        target = (DOC/a["href"]).resolve()
        if target.stem[4:] in CHAPTERS and target.parent==DOC:
            a["href"]="#"+target.stem[4:]
        elif target.is_relative_to(OUT) and (DEST/target.relative_to(OUT)).is_file():
            a["href"]=target.relative_to(OUT).as_posix()
        else:
            # Non-portable project links are citations only, never local dependencies.
            a.unwrap()
    for table in doc.select("table"):
        table.wrap(doc.new_tag("div",attrs={"class":"scroll"}))
    return str(doc)


def build():
    DEST.mkdir(exist_ok=True)
    collect()
    counts = json.loads((OUT/"held-out/recount.json").read_bytes())["counts"]
    with (OUT/"held-out/mcq.csv").open() as f:
        mcq = list(csv.DictReader(f))
    singles = sum(r[k]=="correct" for r in mcq for k in "ABCD")
    pairs = sum(r[k]=="MULTIPLE_MARKS" for r in mcq for k in ("AB","AC","AD","BC","BD","CD"))
    cards = [(f'{counts["blank"]["blank"]}/152',"Clean blank groups"),(f"{singles}/192","MCQ single controls"),
             (f"{pairs}/288","MCQ clear pairs"),("95.17%","Thin-stroke evidence, p18")]
    parts=[HTML,'<div class="cards">'+''.join(f'<div><strong>{v}</strong>{t}</div>' for v,t in cards)+'</div>',
           '<nav>'+''.join(f'<a href="#{n}">{title}</a>' for n,title in zip(CHAPTERS,TITLES))+
           '<a href="#files">Evidence index</a></nav>',
           '<section><h2>1 · White pixels near print</h2><p>Red shows pixels counted by the unchanged legacy test. Open any image for its full resolution. Both objective pages exceeded 15% on clean PDF input.</p>',
           gallery([("heatmaps/000920102-p3.png","Math · 23.8263%"),("heatmaps/000920202-p3.png","Science · 22.7580%"),
                    ("heatmaps/000920102-p1.png","Cover · 14.3007%"),("heatmaps/000920102-p8.png","Subjective · 3.8151%")]),
           '<p class="notes">The 543-case historical run still fails its original assertion. Both result files reproduced byte for byte. The spatial profile is reported separately.</p></section>',
           '<section><h2>2 · Ink inside the protected stencil</h2><p>Original overlay: green usable, red protected, blue paper. Additional-ink overlay: green usable change, blue protected change ≥16. No strokes have been reconstructed.</p>']
    for stem,title in [("p18-2","Math p18 · Thin stroke: 1,279 → 6,836 of 7,183 visible units"),
                       ("p16-1","Math p16 · First partial: raw ambiguous"),("p16-2","Math p16 · Second partial: raw filled")]:
        parts += [f"<h3>{title}</h3>",gallery([(f"outliers/{stem}-{s}.png",label) for s,label in
            (("blank","Trusted print"),("raw","Original grayscale"),("overlay","Original stencil"),
             ("difference","Positive difference"),("corrected","Additional evidence"))],True)]
    parts += ['<p>Both groups now require review before the universal guard. No operational values.</p></section>',
              '<section><h2>3 · Controls and failures</h2><p>Top / bottom crops: before and after perturbation. Red maps show legacy highlights, not ground-truth glare.</p>',
              gallery([("held-out/000934101-p3-blank.png","New blank · Math"),("held-out/000934201-p3-single-0.png","Marked control · Science"),
                       ("held-out/000934101-p3-full-local-1-crop.png","1 px local shift"),("held-out/000934201-p3-full-subpixel-crop.png","Subpixel resampling"),
                       ("adversarial/000933101-p3-thin-stroke-glare-crop.png","Stroke crossing glare"),
                       ("adversarial/000933201-p3-full-group-glare-crop.png","Lost group"),
                       ("adversarial/000933101-p3-full-body-wash-heat.png","Body washout"),
                       ("adversarial/000933201-p3-full-outside-glare-heat.png","Glare outside answers")]),'</section>']
    for i,(name,title) in enumerate(zip(CHAPTERS,TITLES)):
        parts.append(f'<details id="{name}"'+(' open' if not i else '')+f'><summary>{title}</summary>'+
                     chapter(name)+'<a href="#top">Back to top</a></details>')
    parts.append('<section id="files"><h2>Evidence index</h2><p>Extract all files together. The manifest hashes every payload including this HTML, except the manifest itself. <a href="manifest.json">SHA-256 manifest</a></p>')
    for directory in sorted({f.parent for f in DEST.rglob("*") if f.is_file() and "preview" not in f.parts}):
        parts.append(f'<details><summary>{directory.relative_to(DEST).as_posix() or "Root"}</summary><ul>')
        for f in sorted(directory.iterdir()):
            if f.is_file() and f.name not in ("index.html","manifest.json"):
                parts.append(f'<li><a href="{f.relative_to(DEST).as_posix()}">{escape(f.name)}</a></li>')
        parts.append("</ul></details>")
    (DEST/"index.html").write_text("".join(parts)+"</section></main></html>",encoding="utf8")
    files = {f.relative_to(DEST).as_posix():digest(f) for f in sorted(DEST.rglob("*")) if f.is_file() and f.name!="manifest.json"}
    (DEST/"manifest.json").write_text(json.dumps(dict(algorithm="SHA-256",files=files),indent=1))
    with zipfile.ZipFile(ZIP,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for f in [*files,"manifest.json"]:
            z.write(DEST/f, f)
    extracted = OUT/("offline-"+digest(ZIP)[:12])
    with zipfile.ZipFile(ZIP) as z:
        z.extractall(extracted)
    expected = json.loads((extracted/"manifest.json").read_bytes())["files"]
    assert all(digest(extracted/f)==h for f,h in expected.items())
    doc = BeautifulSoup((extracted/"index.html").read_bytes(),"html.parser")
    for tag in doc.select("a[href],img[src]"):
        item = tag.get("href") or tag["src"]
        assert doc.find(id=item[1:]) if item.startswith("#") else (extracted/item).is_file(), item
    for path in extracted.rglob("*.png"):
        assert cv2.imread(str(path), cv2.IMREAD_UNCHANGED) is not None, path
    report = dict(directory=extracted.name,zipSha256=digest(ZIP),payloads=len(files),images=len(list(extracted.rglob("*.png"))),
                  links=len(doc.select("a")),manifestVerified=True)
    print(report)
    (OUT/"package.json").write_text(json.dumps(report,indent=1))


if __name__=="__main__":
    build()
