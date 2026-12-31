"""Render the saved, verified full-page warp; never re-register for an overlay."""

import csv
import hashlib
import json
from html import escape

import cv2
import numpy as np
import pymupdf
from run_osm_geometry import OUT, ROOT, SAMPLES, SCALE, metrics

from src.reliable_omr.booklet.geometry import load_geometry, point_to_pixels


def overlay(path, art, row):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if hashlib.sha256(memoryview(gray)).hexdigest() != row["canonicalHash"]:
        raise ValueError(f"Unbound evidence image: {path}")
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    n = row["page"]
    blue, teal, orange, violet, red = (
        (183, 83, 26),
        (104, 137, 0),
        (0, 138, 238),
        (147, 40, 124),
        (43, 48, 197),
    )

    def pt(x, y):
        return tuple(round(v) for v in point_to_pixels((x, y), 300))

    def note(text, x, y, color, size=0.52):
        cv2.putText(
            image, text, pt(x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA
        )

    cv2.rectangle(image, (1, 1), (image.shape[1] - 2, image.shape[0] - 2), blue, 3)
    for r in (*art.layout["regions"], *art.layout["answerRegions"]):
        if r["page"] not in ("all", n):
            continue
        if r["kind"] == "registration":
            # Rectification maps both sides to the odd frame.
            for i, centre in enumerate(r["crosses"]["odd"]):
                cv2.circle(image, pt(*centre), 40, blue, 3)
                note(("TL", "TR", "BR", "BL")[i], centre[0] - 3, centre[1] - 12, blue)
            continue
        x, y, w, h = r["rectPt"]
        color = (
            teal
            if r["kind"] in ("writing", "rough")
            else blue
            if r["kind"] == "identity"
            else violet
        )
        cv2.rectangle(image, pt(x, y), pt(x + w, y + h), color, 2)
        label = r["regionId"]
        if r.get("tagFieldId"):
            label += " / " + r["tagFieldId"]
        if r["kind"] != "award-excluded":
            note(label, x + 1, y + 5 if color == teal else y - 1, color)
    for field in art.page_fields(n):
        opts = field["options"]
        for option in opts:
            center = pt(*option["centerPt"])
            axes = tuple(round(option[k] * SCALE / 2) for k in ("widthPt", "heightPt"))
            cv2.ellipse(image, center, axes, 0, 0, 360, teal, 2, cv2.LINE_AA)
            for key, color in (
                ("inner", red),
                ("backgroundInner", orange),
                ("backgroundOuter", orange),
            ):
                cv2.circle(
                    image,
                    center,
                    round(option["radiusPt"] * SCALE * option["measurement"][key]),
                    color,
                    1,
                    cv2.LINE_AA,
                )
            cv2.drawMarker(image, center, red, cv2.MARKER_CROSS, 9, 2)
        x, y = opts[0]["centerPt"]
        if field["kind"].endswith("Digit"):
            cv2.line(
                image, pt(x, y - 10), pt(x, opts[-1]["centerPt"][1] + 9), violet, 1
            )
            note(field["fieldId"].split("-")[-1], x - 1, y - 12, violet, 0.58)
            if field["fieldId"].endswith("-1"):
                note(field["fieldId"][:-2], x - 5, y - 31, violet)
        elif field["kind"] == "mcq":
            note(field["fieldId"], x - 40, y + 1, violet, 0.47)
        else:
            note(
                field["fieldId"] + " / " + field["logicalGroup"],
                x - 5,
                y - 9,
                violet,
                0.49,
            )
    return image


STYLE = """
body{margin:0;background:#f5f6f4;color:#162f38;font:15px/1.5 'Segoe UI',sans-serif}
main{max-width:1180px;margin:auto;padding:38px 4vw}h1,h2,h3,p{margin:0 0 12px}h1{font-size:36px;letter-spacing:-1px}
h2{margin-top:38px;border-top:2px solid #254952;padding-top:18px}a{color:#075f72}
aside{padding:16px 20px;border-left:4px solid #c87021;background:#fff3df;margin:20px 0}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;background:white}
td,th{padding:6px 10px;text-align:left;border-bottom:1px solid #dbe4e5}th{background:#174751;color:white}
figure{margin:26px 0 38px;break-inside:avoid}.strip{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:12px}
img{width:100%;border:1px solid #dee1df;display:block;margin:6px 0;background:white}small{color:#53666d}
nav{display:flex;gap:20px;flex-wrap:wrap;margin:20px 0}summary{cursor:pointer;padding:14px 0;font-weight:600}
@media print{main{padding:0}figure{break-before:page}body{background:white}th{color:#173b45}}
"""


def opening_delta(page, row):
    """Phase 1B vector positions vs reference and independently fitted corrected raster."""
    rings = []
    for path in page.get_drawings():
        r = path["rect"]
        if (
            path["type"] == "s"
            and len(path["items"]) == 4
            and 9.45 < r.width < 13
            and abs(r.width - r.height) < 0.1
        ):
            rings.append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
    if row["page"] == 1:
        digits = [(x, y) for x, y in rings if 200 < x < 370 and 320 < y < 450]
        # Exclude the legacy Matric/Inter selector; Matric is fixed in both references.
        choices = sorted(
            [(x, y) for x, y in rings if x < 150 and y > 450], key=lambda v: v[1]
        )
    else:
        digits = [(x, y) for x, y in rings if x > 370 and 165 < y < 350]
        mcqs = sorted(
            [(x, y) for x, y in rings if 410 < y < 530],
            key=lambda v: (round(v[1]), v[0]),
        )
        choices = [
            mcqs[row_index * 16 + group * 4 + opt]
            for group in range(4)
            for row_index in range(6)
            for opt in range(4)
        ]
    before = sorted(digits, key=lambda v: (round(v[0]), v[1])) + choices
    for old, opt in zip(before, row["options"], strict=True):
        x, y = opt["referencePt"]
        yield {
            "template": row["template"],
            "page": row["page"],
            "field": opt["field"],
            "label": opt["label"],
            "referenceX": x,
            "referenceY": y,
            "phase1bX": round(old[0], 4),
            "phase1bY": round(old[1], 4),
            "priorDeltaPt": round(float(np.linalg.norm(np.asarray(old) - [x, y])), 4),
            "registeredX": opt["measuredPt"][0],
            "registeredY": opt["measuredPt"][1],
            "correctedDeltaPt": opt["deviationPt"],
        }


def main():
    report = json.loads((OUT / "validation-report.json").read_bytes())
    summary = report["summary"]
    rows = report["pages"]
    html = [
        f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>OSM | Digital geometry review</title>
    <meta name="viewport" content="width=device-width,initial-scale=1"><style>{STYLE}</style><main>
    <small>OSM / PHASE 2B &nbsp; · &nbsp; TEST ONLY &nbsp; · &nbsp; 30 DEC 2026</small>
    <h1>Registered E-Sheet geometry</h1>
    <p>{summary["identities"]} / 120 pages identified · {summary["headerSymbols"]} header symbols · {summary["coverSymbols"]} cover codes ·
    {summary["aligned"]:,} / {summary["options"]:,} outlines aligned. Maximum centre error {summary["deviationPt"]["max"]} pt.</p>
    <aside><b>Measurement release: HOLD.</b> Printed labels enter the inner masks. The circular background annulus
    also samples elliptical tag outlines. These are geometry checks, not recognition or scanner accuracy.</aside>
    <p>Blank-only geometry probe: {summary["blankStencilProbe"]["nonempty"]} / {summary["blankStencilProbe"]["options"]} nonempty
    stencils on the second print. Residual printed ink: {summary["blankStencilProbe"]["innerInk"]} inner masks,
    {summary["blankStencilProbe"]["backgroundInk"]} elliptical backgrounds. Not applied to observations.</p>
    <nav><a href="#math">Mathematics</a><a href="#science">Science</a><a href="#stress">Resolution &amp; distortion</a>
    <a href="validation-report.json">Full measurements</a><a href="registered-comparison.csv">Registered comparison</a>
    <a href="opening-delta.csv">Opening deltas</a><a href="generated/issuance-manifest.json">Issuance</a></nav>
    <p><b>Overlay key:</b> Blue = canonical page, crosses and identity; green = printed boundary and writing area;
    red = centre and inner mask; orange = background limits; purple = ownership and excluded award columns.
    Select any image for the full-resolution evidence.</p>"""
    ]
    comparisons = []
    differences = []
    for code in sorted({r["template"] for r in rows}):
        subset = [r for r in rows if r["template"] == code and r["case"] == "clean"]
        unique = [r for r in subset if "registeredArtwork" in r]
        art = load_geometry(code, expected_revision=subset[0]["revision"])
        folder = OUT / code
        count = art.layout["page"]["pageCount"]
        name = "math" if count == 34 else "science"
        old = ROOT / "tmp/osm-followup"
        with (ROOT / "docs/osm/evidence/1b" / f"registered-{count}.csv").open() as fh:
            prior = {int(r["page"]): r for r in csv.DictReader(fh)}
        legacy_files = list((old / "generated").glob(f"*{code}*.pdf"))
        if not legacy_files:
            raise FileNotFoundError(
                "Render the unbound Phase 1B harness into tmp/osm-followup/generated first"
            )
        old_pdf = min(legacy_files)
        title = "Mathematics" if count == 34 else "Science"
        html.append(
            f'<h2 id="{name}">{title} · {count} pages</h2><p>{art.revision} · {len(art.layout["fields"])} fields · {len(art.layout["answerRegions"])} regions</p>'
        )
        html.append(
            "<p>Each row covers both serials. Ink comparison excludes the dynamic header; agreement is not a mask test.</p>"
        )
        html.append(
            "<table><tr><th>Page</th><th>Role</th><th>Identities</th><th>Rings / copy</th><th>Max Δ pt</th><th>Ink match</th><th>Evidence</th></tr>"
        )
        for r in unique:
            n = r["page"]
            current = r["registeredArtwork"]
            comparisons.append(
                dict(
                    template=code,
                    page=n,
                    role=r["role"],
                    previousRecall=prior[n]["reference_ink_reproduced"],
                    previousPrecision=prior[n]["generated_ink_in_reference"],
                    **current,
                )
            )
            pair = [v for v in subset if v["page"] == n]
            identified = sum(v["identity"] == "correct" for v in pair)
            dev = metrics(
                [
                    d["deviationPt"]
                    for v in pair
                    for d in v["options"]
                    if "deviationPt" in d
                ]
            )
            link = (
                f'<a href="#{name}{n}">Review</a>'
                if n in SAMPLES[count]
                else '<a href="validation-report.json">JSON</a>'
            )
            html.append(
                f"<tr><td>{n:02d}</td><td>{r['role']}</td><td>{identified}/2</td><td>{len(r['options'])}</td><td>{dev['max'] if dev else '—'}</td><td>{'Yes' if current['matches'] else 'Different'}</td><td>{link}</td></tr>"
            )
        html.append("</table>")
        with pymupdf.open(old_pdf) as legacy:
            for r in unique:
                n = r["page"]
                if n not in SAMPLES[count]:
                    continue
                if n in (1, 3):
                    differences.extend(opening_delta(legacy[n - 1], r))
                base = f"page-{n:02d}-"
                annotated = overlay(folder / (base + "registered.png"), art, r)
                if not cv2.imwrite(str(folder / (base + "overlay.png")), annotated):
                    raise OSError("Cannot save overlay")
                versions = [("reference", "Reference")]
                if n <= 4:
                    legacy[n - 1].get_pixmap(dpi=150, colorspace=pymupdf.csGRAY).save(
                        str(folder / (base + "before.png"))
                    )
                    versions.append(("before", "Phase 1B print"))
                versions.extend(
                    [
                        ("generated", "Corrected print"),
                        ("registered", "Registered"),
                        ("overlay", "Geometry overlay"),
                    ]
                )
                html.append(
                    f'<figure id="{name}{n}"><h3>{title} / {n:02d} · {r["role"]}</h3><div class="strip">'
                )
                for key, caption in versions:
                    path = f"{code}/{base}{key}.png"
                    html.append(
                        f'<a href="{path}">{caption}<img loading="lazy" alt="{title} {n} {caption}" src="{path}"></a>'
                    )
                html.append("</div></figure>")
    with (OUT / "registered-comparison.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    with (OUT / "opening-delta.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(differences[0]))
        writer.writeheader()
        writer.writerows(differences)
    html.append(
        '<h2 id="stress">Resolution &amp; distortion</h2><table><tr><th>Serial</th><th>Page</th><th>DPI</th><th>Case</th><th>Result</th><th>Hold evidence</th></tr>'
    )
    for r in rows:
        if r["case"] != "clean":
            why = escape("; ".join(r.get("reason", [])))
            html.append(
                f"<tr><td>{r['serial']}</td><td>{r['page']}</td><td>{r['dpi']}</td><td>{r['case']}</td><td>{r['geometry']}</td><td>{why}</td></tr>"
            )
    (OUT / "review.html").write_text(
        "".join(html) + "</table></main></html>", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
