"""Independent evidence recount. Does not import sampling, fields or the validation runner."""
import ast
import base64
import csv
import hashlib
import json
import math
import subprocess
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO.parent
BASE = ROOT / "artifacts/osm/phase-2b"
OUT = ROOT / "artifacts/osm/phase-2b1"
LIB = REPO / "src/reliable_omr"
sys.path.insert(0, str(REPO))
from src.reliable_omr.booklet.reader import BookletPageReader
from src.reliable_omr.imaging import iter_pdf_pages
from src.reliable_omr.quality import assess_input_quality

cv2.setNumThreads(2)


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def check_source():
    path = "src/reliable_omr/bubbles.py"
    before = subprocess.check_output(["git", "show", "HEAD:"+path], cwd=REPO)
    after = (REPO/path).read_bytes()
    a, b = ast.parse(before), ast.parse(after)
    def extraction(tree):
        node = next(n for n in tree.body if getattr(n, "name", "") == "extract_bubble_features")
        tree.body.remove(node)
        return node
    old, new = extraction(a), extraction(b)
    assert ast.dump(a) == ast.dump(b)  # includes classifier, resolver and School callers
    assert new.args.kwonlyargs.pop().arg == "sample"
    assert new.args.kw_defaults.pop().value is None
    branch = new.body[1]
    assert ast.unparse(branch.test) == "sample is not None"
    new.body[1:2] = branch.orelse
    assign = next(n for n in new.body if ast.unparse(n).startswith("local = "))
    new.body.remove(assign)
    local = next(n for n in new.body if ast.unparse(n).startswith("local_pixels = "))
    assert ast.unparse(local.value) == "crop[local]"
    local.value.slice = assign.value
    assert ast.dump(old) == ast.dump(new)
    return "default path AST equivalent; remaining AST identical"


def recount():
    geo = ROOT / "docs/osm/geometry/OSM_GEOMETRY_v2.json"
    digest = hash_bytes(geo.read_bytes())
    assert digest == "04afbf5fe794ba5e4d00d33a4294893e9a528b25829ea177089b54ae9b48efd2"
    for copy in (LIB/"booklet/layouts/osm_geometry_v2.json", ROOT/"KeapLearnNew/docs/osm/geometry"/geo.name):
        assert hash_bytes(copy.read_bytes()) == digest
    layouts = json.loads(geo.read_bytes())["layouts"]
    previous = {(p["serial"], p["page"]): p for p in json.loads((BASE/"validation-report.json").read_bytes())["pages"]
                if p["case"] == "clean" and p["dpi"] == 300}
    reader = BookletPageReader()
    counts = Counter()
    minimum = 1e9
    results = {}
    glare = {}
    for code, layout in layouts.items():
        path = LIB / "booklet/layouts/digital-v1" / (code+".mask")
        pack = json.loads(zlib.decompress(path.read_bytes()))
        binding = pack["binding"]
        assert binding["template"] == code and binding["geometryFile"] == digest
        assert binding["geometry"] == layout["geometryDigest"] and binding["artwork"] == layout["artworkSha256"]
        assert binding["revision"] == layout["layoutId"]+"@2.1.0"
        assert binding["profile"] == "osm-digital-measurement@1"
        fields = defaultdict(list)
        for f in layout["fields"]:
            fields[f["page"]].append(f)
        assert set(pack["pages"]) == set(map(str, fields))
        serials = sorted(set(s for (s, p), v in previous.items() if v["template"] == code))
        assert len(serials) == 2
        other = (BASE/"generated"/f"TEST_ONLY_{code}_{serials[1]}.pdf").read_bytes()
        assert hash_bytes(other) == previous[serials[1], 3]["pdfSha256"]
        for index, image in enumerate(iter_pdf_pages(other, 300, len(layout["page"]["pageRoles"]), 60000000), 1):
            if index > 3:
                break
            if index not in (1, 3):
                continue
            second = reader.read_registered_page(image)
            assert second.canonical_sha256 == previous[serials[1], index]["canonicalHash"]
            quality = assess_input_quality(second.canonical, {"quality": {
                "min_short_edge_px": {"scanner": 180}, "min_blur_variance": {"scanner": 1},
                "max_glare_fraction": .15, "glare_threshold": 250}}, "scanner")
            glare[f"{serials[1]}-{index}"] = quality.metrics
            if index == 3:
                page = second.canonical
                local = cv2.GaussianBlur(page, (0, 0), sigmaX=min(page.shape)/120)
                bright = (page >= 250) & (page.astype(np.int16)-local >= 12)
                overlay = cv2.cvtColor(page, cv2.COLOR_GRAY2BGR)
                overlay[bright] = [20, 90, 230]
                cv2.imwrite(str(OUT/f"glare-{serials[1]}.png"), cv2.resize(overlay, (620,877), interpolation=cv2.INTER_AREA))
        pdf = (BASE/"generated"/f"TEST_ONLY_{code}_{serials[0]}.pdf").read_bytes()
        assert hash_bytes(pdf) == binding["blankPdf"] == previous[serials[0], 1]["pdfSha256"]
        for n, raw in enumerate(iter_pdf_pages(pdf, 300, len(layout["page"]["pageRoles"]), 60000000), 1):
            if n not in fields:
                continue
            page = reader.read_registered_page(raw)
            assert page.canonical_sha256 == previous[serials[0], n]["canonicalHash"]
            crop = page.canonical
            taken = set()
            masks = pack["pages"][str(n)]
            assert set(masks) == {f["fieldId"] for f in fields[n]}
            footprints = []
            for f in fields[n]:
                fid = f["fieldId"]
                assert set(masks[fid]) == {o["label"] for o in f["options"]}
                counts["fields"] += 1
                for o in f["options"]:
                    label = o["label"]
                    counts[o["shape"]] += 1
                    x, y = [v*300/72-.5 for v in o["centerPt"]]
                    a, b = [v*300/144 for v in (o["widthPt"], o["heightPt"])]
                    for ox, oy, oa, ob in footprints:
                        # Separating line perpendicular to the line of centres.
                        dx, dy = x-ox, y-oy
                        gap = math.hypot(dx, dy) - 1.18*(math.hypot(a*dx,b*dy)+math.hypot(oa*dx,ob*dy))/math.hypot(dx,dy)
                        minimum = min(minimum, gap)
                        assert gap >= 0
                    footprints.append((x,y,a,b))
                    ex, ey = math.ceil(a*1.18)+1, math.ceil(b*1.18)+1
                    x0, y0 = int(x)-ex, int(y)-ey
                    assert x0 >= 0 and y0 >= 0
                    block = crop[y0:y0+2*ey+1, x0:x0+2*ex+1]
                    assert block.shape == (2*ey+1, 2*ex+1)
                    v, u = np.indices(block.shape)
                    d2 = ((u+x0-x)/a)**2 + ((v+y0-y)/b)**2
                    inner = d2 <= .55**2
                    bg = (1.10**2 <= d2) & (d2 <= 1.18**2)
                    ids = set(((v+y0)*crop.shape[1]+u+x0)[d2 <= 1.18**2].tolist())
                    assert taken.isdisjoint(ids)
                    taken.update(ids)
                    bits, ref = map(base64.b64decode, masks[fid][label])
                    protected = np.unpackbits(np.frombuffer(bits, np.uint8))[:block.size].reshape(block.shape).astype(bool)
                    dilated = np.lib.stride_tricks.sliding_window_view(np.pad(block < 128, 1), (3,3)).any((2,3))
                    assert np.array_equal(protected, dilated & inner)
                    assert ref == block[protected].tobytes()
                    assert protected.any() and not (block[bg] < 128).any()
                    results[serials[1], str(n), fid, label] = (int((inner & ~protected).sum()), int(bg.sum()))
    assert len(results) == 1002 and counts == {"fields":152, "circle":604, "ellipse":398}
    return results, dict(counts=counts, minSeparationPx=minimum, geometry=digest, source=check_source(), glare=glare)


def audit():
    expected, report = recount()
    val = json.loads((OUT/"held-out/validation.json").read_bytes())
    with (OUT/"held-out/options.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    options = defaultdict(set)
    groups = defaultdict(set)
    for row in rows:
        key = tuple(row[k] for k in ("serial", "page", "field", "option"))
        assert key not in options[row["case"]]
        options[row["case"]].add(key)
        assert expected[key] == (int(row["usablePx"]), int(row["backgroundPx"]))
        assert 0 <= int(row["keptInk"]) <= int(row["addedInk"]) <= int(row["footprintInk"])
        if row["case"] == "blank":
            assert not row["quality"] and int(row["innerInkPx"]) == int(row["backgroundInkPx"]) == 0
    for g in val["groups"]:
        key = g["serial"], str(g["page"]), g["field"]
        assert key not in groups[g["case"]]
        groups[g["case"]].add(key)
        if g["case"] == "blank":
            assert not g["newFalse"]
            assert g["holds"] == (["excessive_glare"] if g["page"] == 3 else [])
        if g["case"] == "adjacent":
            assert g["invalid"] and "contaminated_background" in g["holds"]
    for name in ("blank","full","light","partial","off-centre","tick","cross","erasure",
                 "multiple","single","stray","over-label","adjacent"):
        assert options[name] == set(expected)
        assert groups[name] == {k[:3] for k in expected}
    for p in val["pages"]:
        subset = {k for k in expected if k[:2] == (p["serial"], str(p["page"]))}
        assert subset and (subset <= options[p["case"]] if p["measured"] else p["holds"])
    report.update(rows=len(rows), groups=len(val["groups"]), cases=len(val["pages"]),
                  cleanQualityHolds=sum(bool(g["holds"]) for g in val["groups"] if g["case"]=="blank"),
                  cleanFalseFilled=sum(g["newFalse"] for g in val["groups"] if g["case"]=="blank"),
                  invalidAdjacent=sum(g["invalid"] for g in val["groups"] if g["case"] == "adjacent"),
                  inputs={name: hash_bytes((OUT/"held-out"/name).read_bytes()) for name in ("options.csv","validation.json")})
    print(json.dumps(report, indent=2))
    (OUT/"audit.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    audit()

