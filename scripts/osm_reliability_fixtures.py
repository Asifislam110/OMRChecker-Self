"""TEST_ONLY OSM ink and optics v2.2.0. Truth is never an input to assessment."""
from itertools import combinations
import json

import cv2
import numpy as np
import pymupdf

from build_osm_masks import ROOT, verified, ARCHIVE, MANIFEST_SHA
from src.reliable_omr.booklet.geometry import load_geometry
from src.reliable_omr.booklet.measurement import MASK_DIR

OUT = ROOT/"artifacts/osm/phase-2b2"
PRINTS = OUT/"prints"
VERSION = "digital-challenges@2.2.0"
SPLITS = {"development": ("000931", 14037), "calibration": ("000932", 31981),
          "adversarial": ("000933", 64187), "held-out": ("000934", 95267)}
STYLES = ("full", "light", "heavy", "black", "blue", "partial", "thin", "offcentre",
          "tick", "cross", "erasure", "overlap", "stray")
TRANSFORMS = ("translation", "subpixel", "scale", "rotation", "perspective", "jpeg",
              "blur", "contrast", "uneven", "local-0.25", "local-0.5", "local-1",
              "local-2", "150dpi", "200dpi", "300dpi", "600dpi")
DEFECTS = ("global", "body-wash", "group-glare", "label-glare", "stroke-glare",
           "outside-glare", "missing-region", "damaged-cross", "missing-crosses")
PAIRS = tuple(combinations(range(4), 2))
cv2.setNumThreads(1)


def manifest():
    original = json.loads(verified(ARCHIVE/"issuance-manifest.json", MANIFEST_SHA))
    original["booklets"] = [json.loads(json.dumps(b).replace("000920", prefix))
                            for prefix, _ in SPLITS.values() for b in original["booklets"][::2]]
    return original


def inputs(split):
    issued = json.loads((PRINTS/"issuance.json").read_bytes())
    assert issued == manifest()
    return [b for b in issued["booklets"] if b["bookletSerial"].startswith(SPLITS[split][0])]


def setup(b):
    code = b["templateCode"]
    path = PRINTS/f"TEST_ONLY_{code}_{b['bookletSerial']}.pdf"
    art = load_geometry(code, expected_revision=b["geometryRevision"])
    return art, (MASK_DIR/(code+".mask")).read_bytes(), path


def raster(pdf, n, dpi=300):
    pix = pdf[n-1].get_pixmap(matrix=pymupdf.Matrix(dpi/72, dpi/72), colorspace=pymupdf.csGRAY)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)


def point(frame, opt):
    q = np.linalg.inv(frame.read.registration.transform) @ [*opt.center_px, 1]
    return q[:2]/q[2]


def pattern(template, case, rng):
    truth = {}
    for field in template.fields:
        count = len(field.options)
        if case.startswith("single-"):
            i = int(case.split("-")[1])
            indices = {i: "black"} if i < count else {}
        elif case.startswith("pair-"):
            indices = {int(k): "full" for k in case[5:]} if field.kind == "mcq" else {}
        elif case == "mixed":
            indices = {i: str(rng.choice(STYLES)) for i in range(count)}
        elif case == "double-partial":
            indices = {0: "partial", 1: "partial"}
        elif case == "strong-weak":
            indices = {0: "full", 1: "thin"}
        elif case == "adjacent":
            indices = {0: "full", 1: "edge"}
        elif case == "blank":
            indices = {}
        else:
            indices = {0: case}
        for i, style in indices.items():
            truth[field.field_id, field.options[i].label] = style
    return truth


def draw(source, template, frame, truth, rng, *, variant=False, scale=1):
    result = source.copy()
    for field in template.fields:
        for opt in field.options:
            style = truth.get((field.field_id, opt.label))
            if not style:
                continue
            r = opt.radius_px * scale
            pos = point(frame, opt) * scale
            x, y = np.rint(pos + rng.uniform(-1.25, 1.25, 2)*scale).astype(int)
            k = int(1.55*r)
            crop = result[y-k:y+k+1, x-k:x+k+1]
            layer = np.full_like(crop, 255)
            shade = {"black": 8, "heavy": 58, "light": 177, "erasure": 219,
                     "blue": int(cv2.cvtColor(np.uint8([[[173, 49, 24]]]), cv2.COLOR_BGR2GRAY)[0, 0])}.get(style, 22)
            strokes = {"tick": [(-.50, 0), (-.19, .31), (.58, -.47)],
                       "cross": [(-.49, -.48), (.51, .49)],
                       "thin": [(-.42, .27), (.44, -.25)],
                       "stray": [(.42, -.08), (.67, .10)],
                       "overlap": [(-.39, 0), (.39, 0)]}
            if style in strokes:
                pts = np.rint(k+r*np.array(strokes[style])).astype(np.int32)
                width = max(1, round(scale*{"thin": 1, "stray": 2, "overlap": 3}.get(style, 4)))
                cv2.polylines(layer, [pts], False, shade, width, cv2.LINE_AA)
                if style == "cross":
                    cv2.polylines(layer, [np.column_stack((pts[:, 0], 2*k-pts[:, 1]))],
                                  False, shade, width, cv2.LINE_AA)
            elif style == "edge":
                direction = np.subtract(field.options[0].center_px, opt.center_px)
                center = tuple(np.rint(k + 1.14*r*direction/np.linalg.norm(direction)).astype(int))
                cv2.circle(layer, center, round(5*scale), 0, -1)
            else:
                radius = {"partial": rng.uniform(.24, .39), "offcentre": .39}.get(style, .69)*r
                center = (k + (round(.39*r) if style == "offcentre" else 0), k)
                axes = (round(radius), round(radius * (rng.uniform(.92, 1.06) if variant else 1)))
                cv2.ellipse(layer, center, axes, int(rng.integers(-25, 26)), 0, 360, shade, -1, cv2.LINE_AA)
                if style == "erasure":
                    layer[rng.random(layer.shape) < .45] = 255
            np.minimum(crop, layer, out=crop)
    return result


def alter(img, frame, template, kind, variant=False):
    h, w = img.shape
    f = next(f for f in template.fields if f.kind == "mcq")
    x, y = np.rint(point(frame, f.options[0])).astype(int)
    if kind in ("translation", "subpixel", "rotation", "scale"):
        angle = (1.13 if variant else -.86) if kind == "rotation" else 0
        m = cv2.getRotationMatrix2D((w/2, h/2), angle, .972 if kind == "scale" else 1)
        m[:, 2] += {"translation": [9, -6], "subpixel": [.34, -.48]}.get(kind, [0, 0])
        return cv2.warpAffine(img, m, (w, h), borderValue=255)
    if kind == "perspective":
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        m = cv2.getPerspectiveTransform(corners, corners+np.float32([[11, 4], [-9, 11], [-4, -19], [17, -2]]))
        return cv2.warpPerspective(img, m, (w, h), borderValue=255)
    if kind == "jpeg":
        return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 51 if variant else 68])[1], 0)
    if kind == "blur":
        return cv2.GaussianBlur(img, (9, 9), 1.65 if variant else 1.2)
    if kind in ("contrast", "global"):
        a = .09 if kind == "global" else .58
        return cv2.convertScaleAbs(img, alpha=a, beta=255*(1-a))
    if kind == "uneven":
        return (img*np.linspace(.72, 1, w, dtype=np.float32)).astype(np.uint8)
    out = img.copy()
    if kind.startswith("local-"):
        offset = float(kind[6:])
        patch = out[y-64:y+64, x-100:x+350]
        patch[:] = cv2.warpAffine(patch, np.float32([[1, 0, offset], [0, 1, -offset/2]]),
                                  patch.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
    elif kind == "body-wash":
        out[510:3200] = cv2.convertScaleAbs(img[510:3200], alpha=.12, beta=224)
    elif kind == "missing-region":
        out[y-36:y+36, x-36:x+36] = 255
    elif kind in ("damaged-cross", "missing-crosses"):
        for i, (u, v) in enumerate(frame.read.registration.cross_centres_px.values()):
            if i == 0 or kind == "missing-crosses":
                out[round(v)-50:round(v)+50, round(u)-50:round(u)+50] = 255
    elif kind == "group-glare":
        end = round(point(frame, f.options[-1])[0])
        out[y-32:y+32, x-32:end+32] = 255
    elif kind in ("outside-glare", "stroke-glare", "label-glare"):
        center, radius = {"outside-glare": ((1100, 2860), 85),
                          "stroke-glare": ((x+4, y), 14), "label-glare": ((x, y), 8)}[kind]
        cv2.circle(out, center, radius, 255, -1)
    else:
        raise ValueError(kind)
    return out
