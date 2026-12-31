"""Compile reviewed structural ownership + PDF vector paths into a digital-only revision."""

import hashlib
import json
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "KeapLearnNew/docs/OSM_Copilot_Implementation_Package_v2"
DEST = ROOT / "docs/osm/geometry/OSM_GEOMETRY_v2.json"
LAYOUTS = ROOT / "OMRChecker-Self/src/reliable_omr/booklet/layouts"
REGISTRATION = json.loads((LAYOUTS / "pecta_a4_cross_v1.json").read_text())
MAP = "templates/OSM_LAYOUT_MAP_v1.json"
ROLES = {
    "cover": "cover",
    "notForUse": "not-for-use",
    "objectiveAward": "objective-award",
    "shortAnswer": "short-answer",
    "longAnswer": "long-answer",
    "roughWork": "rough-work",
}
MASK = {
    "inner": 0.55,
    "ringInner": 0.82,
    "ringOuter": 1.06,
    "backgroundInner": 1.10,
    "backgroundOuter": 1.18,
    "labelExclusion": "required-before-recognition",
    "status": "smoke-only",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rounded(*values):
    return [round(v, 4) for v in values]


def measure(template):
    code = template["templateCode"]
    source = PACKAGE / template["source"]
    reference_hash = digest(source.read_bytes())
    roles = {
        n: ROLES[key] for key, pages in template["pageRoles"].items() for n in pages
    }
    crosses = {
        side: list(REGISTRATION["crosses"][side].values()) for side in ("odd", "even")
    }
    regions = [
        {
            "regionId": "registration-crosses",
            "kind": "registration",
            "page": "all",
            "crosses": crosses,
        }
    ]
    for name, section in (
        ("header", "symbols"),
        ("header", "labels"),
        ("cover", "symbols"),
    ):
        for r in REGISTRATION[name][section]:
            regions.append(
                {
                    "regionId": r["role"],
                    "kind": "identity",
                    "page": 1 if name == "cover" else "all",
                    "rectPt": r["rect_pt"],
                }
            )
    fields, answers = [], []
    with pymupdf.open(source) as doc:
        if len(doc) != template["expectedPageCount"] or set(roles) != set(
            range(1, len(doc) + 1)
        ):
            raise ValueError("Unexpected page count or role")
        for n, page in enumerate(doc, 1):
            if (
                page.rotation
                or page.cropbox_position != (0, 0)
                or abs(page.rect.width - 595.2756) > 0.1
                or abs(page.rect.height - 841.8898) > 0.1
            ):
                raise ValueError(f"Unreviewed media/crop/rotation: {code} {n}")
            side = "odd" if n % 2 else "even"
            dx, dy = [a - b for a, b in zip(crosses["odd"][0], crosses[side][0])]
            paths = page.get_drawings()
            rings = []
            for path in paths:
                r = path["rect"]
                if (
                    path["type"] == "s"
                    and len(path["items"]) == 4
                    and all(i[0] == "c" for i in path["items"])
                    and 9 < r.width < 15
                    and 9 < r.height < 15
                ):
                    rings.append(
                        (
                            (r.x0 + r.x1) / 2 + dx,
                            (r.y0 + r.y1) / 2 + dy,
                            r.width,
                            r.height,
                            path["width"],
                        )
                    )

            def field(key, kind, labels, positions, slot=None, group=None, *, n=n):
                options = []
                for label, (x, y, w, h, stroke) in zip(labels, positions, strict=True):
                    options.append(
                        {
                            "label": str(label),
                            "centerPt": rounded(x, y),
                            "widthPt": round(w, 4),
                            "heightPt": round(h, 4),
                            "radiusPt": round(min(w, h) / 2, 4),
                            "strokePt": round(stroke, 4),
                            "shape": "ellipse" if abs(w - h) > 0.01 else "circle",
                            "expectedOutline": "printed-ring",
                            "measurement": MASK,
                        }
                    )
                fields.append(
                    {
                        "fieldId": key,
                        "kind": kind,
                        "page": n,
                        "pageRole": roles[n],
                        "slot": slot or key,
                        "logicalGroup": group or key,
                        "options": options,
                    }
                )

            if n in (1, 3):
                digits = sorted(
                    (
                        r
                        for r in rings
                        if (
                            r[0] > 180 and 300 < r[1] < 460
                            if n == 1
                            else r[0] > 370 and 165 < r[1] < 325
                        )
                    ),
                    key=lambda r: (round(r[0]), r[1]),
                )
                if len(digits) != 100:
                    raise ValueError(
                        f"Expected 100 digit rings on {code} page {n}, got {len(digits)}"
                    )
                for col in range(10):
                    kind, prefix, start = (
                        (
                            ("rollDigit", "rollDigit", 0)
                            if col < 6
                            else ("paperCodeDigit", "paperCode", 6)
                        )
                        if n == 1
                        else (
                            ("paperCodeDigit", "objectivePaperCode", 0)
                            if col < 4
                            else ("examinerDigit", "examiner", 4)
                        )
                    )
                    field(
                        f"{prefix}-{col - start + 1}",
                        kind,
                        "0123456789",
                        digits[col * 10 : col * 10 + 10],
                    )
            if n == 1:
                choices = sorted(
                    (r for r in rings if r[0] < 150 and 320 < r[1] < 460),
                    key=lambda r: r[1],
                )
                for i, (key, labels) in enumerate(
                    [
                        ("examPart", ["1", "2"]),
                        ("session", ["Annual", "SecondAnnual"]),
                        ("shift", ["Morning", "Evening"]),
                    ]
                ):
                    field(key, key, labels, choices[2 * i : 2 * i + 2])
            if n == 3:
                mcq = sorted(
                    (r for r in rings if 400 < r[1] < 550),
                    key=lambda r: (round(r[1]), r[0]),
                )
                if len(mcq) != 96:
                    raise ValueError(f"Unexpected objective ring count: {len(mcq)}")
                for i in range(24):
                    col, row = divmod(i, 6)
                    start = row * 16 + col * 4
                    field(
                        f"mcq-{i + 1:02d}",
                        "mcq",
                        "ABCD",
                        mcq[start : start + 4],
                        f"physical-{i + 1:02d}",
                    )
                award = sorted(
                    (r for r in rings if r[1] > 570), key=lambda r: (round(r[0]), r[1])
                )
                if len(award) != 210:
                    raise ValueError("Unreviewed award grid")
                for i in range(21):
                    column = award[10 * i : 10 * i + 10]
                    x, y, w, h, _ = column[0]
                    regions.append(
                        {
                            "regionId": f"award-{i + 1:02d}",
                            "page": 3,
                            "kind": "award-excluded",
                            "rectPt": rounded(
                                x - w / 2, y - h / 2, w, column[-1][1] - y + h
                            ),
                            "centersPt": [rounded(*v[:2]) for v in column],
                        }
                    )
            if n < 5:
                continue
            (frame,) = [
                p["rect"]
                for p in paths
                if p["rect"].width > 450 and p["rect"].height > 600
            ]

            def region(key, top, bottom, tag=None, *, frame=frame, dx=dx, n=n):
                answers.append(
                    {
                        "regionId": key,
                        "page": n,
                        "pageRole": roles[n],
                        "kind": "rough" if not tag else "writing",
                        "tagFieldId": tag,
                        "rectPt": rounded(
                            frame.x0 + dx + 1, top, frame.width - 2, bottom - top
                        ),
                    }
                )

            bottom = frame.y1 + dy - 1
            short = [s for s in template["shortAnswerSlots"] if s["page"] == n]
            if short:
                count = len(template["shortRomanOptions"])
                ordered = sorted(rings, key=lambda r: (round(r[1]), r[0]))
                if len(ordered) != len(short) * count:
                    raise ValueError(f"Unexpected Roman slots: {code} {n}")
                for i, s in enumerate(short):
                    key = f"roman-p{n:02d}-s{s['slot']}"
                    row = ordered[i * count : (i + 1) * count]
                    field(
                        key,
                        "romanTag",
                        template["shortRomanOptions"],
                        row,
                        f"slot-{s['slot']}",
                        f"Q{s['preprintedGroup']}",
                    )
                    end = (
                        ordered[(i + 1) * count][1] - 13
                        if i + 1 < len(short)
                        else bottom
                    )
                    region(f"writing-{key}", row[0][1] + 13, end, key)
            elif roles[n] == "long-answer":
                idx, g = next(
                    (i, g)
                    for i, g in enumerate(template["longAnswerGroups"], 1)
                    if n in g["pages"]
                )
                key = f"long-number-p{g['tagPage']:02d}"
                if n == g["tagPage"]:
                    row = sorted(rings)
                    split = len(g["questionOptions"])
                    field(
                        key,
                        "longNumber",
                        g["questionOptions"],
                        row[:split],
                        f"group-{idx}",
                        f"long-{idx}",
                    )
                    if g["partOptions"]:
                        field(
                            f"long-part-p{n:02d}",
                            "longPart",
                            g["partOptions"],
                            row[split:],
                            f"group-{idx}-part",
                            f"long-{idx}",
                        )
                elif rings:
                    raise ValueError("Unexpected continuation rings")
                region(f"long-p{n:02d}", frame.y0 + dy + 35, bottom, key)
            else:
                region(f"rough-p{n:02d}", frame.y0 + dy + 1, bottom)
    layout = {
        "schemaVersion": "2.0",
        "workflow": "OSM",
        "templateId": code,
        "layoutId": "pecta-sargodha-" + code.removeprefix("BISE-SGD-MATRIC-").lower(),
        "layoutVersion": "2.1.0",
        "registrationRevision": "pecta-a4-cross@1",
        "status": "digitally-measured",
        "releaseStatus": "development-only",
        "artworkRevision": "esheet-test-only-opening-v2",
        "artworkSha256": reference_hash,
        "geometryDigest": None,
        "structuralMapReference": MAP,
        "calibrationProfileReference": None,
        "provenance": {
            "sourceReferencePdf": template["source"],
            "referenceArtworkSha256": reference_hash,
            "structuralMapSha256": digest((PACKAGE / MAP).read_bytes()),
            "physicalCalibration": "NOT_PERFORMED",
            "measurementMethod": "PDF vector outlines; reverse-side translation to odd cross frame; writing frame inset",
        },
        "page": {
            "physicalSizeMm": [210, 297],
            "physicalSizePt": [595.2756, 841.8898],
            "canonicalDpi": 300,
            "canonicalSizePx": [2480, 3508],
            "coordinateConvention": "PDF points; top left, right/down; odd cross frame",
            "registration": "four-cross-homography",
            "pageCount": len(roles),
            "pageRoles": {str(n): roles[n] for n in sorted(roles)},
        },
        "fields": fields,
        "regions": regions,
        "answerRegions": answers,
        "validationEvidence": {
            "expectedPhysicalMcqPositions": 24,
            "expectedMcqOptions": 96,
            "expectedShortSlots": len(template["shortAnswerSlots"]),
            "expectedLongGroups": len(template["longAnswerGroups"]),
            "report": "artifacts/osm/phase-2b/validation-report.json",
            "maskPolicy": "HOLD printed labels and elliptical outlines; synthetic smoke only",
        },
    }
    layout["geometryDigest"] = digest(
        json.dumps(layout, sort_keys=True, separators=(",", ":")).encode()
    )
    return layout


def compile_artifact():
    templates = json.loads((PACKAGE / MAP).read_text())["templates"]
    return {
        "schemaVersion": "2.0",
        "workflow": "OSM",
        "coordinateConvention": "Canonical odd-side registered A4 points, top left, x right, y down",
        "layouts": {t["templateCode"]: measure(t) for t in templates},
    }


if __name__ == "__main__":
    print(json.dumps(compile_artifact(), indent=2))
