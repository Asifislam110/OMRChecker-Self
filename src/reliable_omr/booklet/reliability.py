"""Optional TEST_ONLY reference diagnostics. Not imported by either service route."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from ..types import BubbleStatus, MarkStatus
from .measurement import REVISIONS, _samples, binding, load_geometry, measure_registered
from .registered import fingerprint

PROFILE = "osm-digital-reliability@2.2.0"
PINS_SHA = "d139ee7b2dcd1f6c2a74bb8dc08ca318cb08ab2f3fe2766859fc2190d782a6a1"


@dataclass(frozen=True)
class Decision:
    state: str
    reasons: tuple[str, ...] = ()
    position: int | None = None  # synthetic control index only, never a released answer
    value: None = None


def decide(raw, evidence, issues=()):
    """Conservative veto only. Never promote an ambiguous shared result to a single."""
    bubbles = raw.bubbles
    if len(bubbles) < 2 or len(evidence) != len(bubbles):
        return Decision("QUALITY_HOLD", ("incomplete_group",))
    defects = [*issues, *(c for e in evidence for c in e["reasons"])]
    invalid = any(b.status == BubbleStatus.INVALID for b in bubbles)
    if invalid:
        defects.append("INVALID_COMPETITOR")
    active = [i for i, (b, e) in enumerate(zip(bubbles, evidence))
              if b.status != BubbleStatus.EMPTY or e["signal"] != "quiet"]
    clear = [i for i in active if bubbles[i].status == BubbleStatus.FILLED
             and evidence[i]["signal"] == "strong"]
    if defects:
        return Decision("QUALITY_HOLD" if issues or not invalid or "registration_uncertain" in defects
                        or "visibility_loss" in defects else "INVALID_COMPETITOR",
                        tuple(dict.fromkeys(defects)))
    if len(clear) >= 2:
        return Decision("MULTIPLE_MARKS", ("multiple_marks",))
    if len(active) > 1:
        return Decision("AMBIGUOUS_COMPETITOR", ("AMBIGUOUS_COMPETITOR",))
    if not raw.review_reasons:
        if not active and raw.status == MarkStatus.EMPTY:
            return Decision("BLANK_CANDIDATE")
        if clear and raw.status == MarkStatus.FILLED and raw.answer == bubbles[clear[0]].option:
            return Decision("SINGLE_CANDIDATE", position=clear[0])
    return Decision("INSUFFICIENT_OBSERVABLE_EVIDENCE", ("INSUFFICIENT_OBSERVABLE_EVIDENCE",))


def reference(art, n, image):
    if image is None:
        raise ValueError("missing_blank_reference")
    pins = Path(__file__).with_name("layouts")/"reliability-v2.json"
    try:
        data = pins.read_bytes()
    except OSError as exc:
        raise ValueError("missing_blank_reference") from exc
    if hashlib.sha256(data).hexdigest() != PINS_SHA:
        raise ValueError("incompatible_blank_reference")
    record = json.loads(data)[art.template_id]
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.shape != art.page_size_px[::-1]:
        raise ValueError("incompatible_blank_reference")
    frozen = np.frombuffer(image.tobytes(), np.uint8).reshape(image.shape)
    if record["binding"] != binding(art) or record["pages"].get(str(n)) != fingerprint(frozen):
        raise ValueError("incompatible_blank_reference")
    return frozen


def displacement(ref, gray, xy):
    """Estimate only. Never feed this residual back into the warp or ink measurement."""
    x, y = xy
    target = ref[y-10:y+11, x-10:x+11]

    def peak(image):
        area = image[y-13:y+14, x-13:x+14]
        c = cv2.matchTemplate(area, target, cv2.TM_CCOEFF_NORMED)
        _, score, _, (i, j) = cv2.minMaxLoc(c)
        if i in (0, 6) or j in (0, 6):
            return np.array([i, j]), -1.
        def sub(a, b, d):
            return .5*(d-a)/max(2*b-a-d, 1e-8)
        return np.array([i+sub(*c[j, i-1:i+2]), j+sub(*c[j-1:j+2, i])]), score

    origin, _ = peak(ref)
    offset, score = peak(gray)
    return float(np.linalg.norm(offset-origin)), score


def landmarks(ref, art, template, samples):
    """Reference-only corners; search support also excludes crosses, identity and writing."""
    valid = np.zeros_like(ref, np.uint8)
    valid[470:-180, 100:-100] = 1
    if template.page_number == 1:
        valid[:780, :550] = 0
    for box in art.layout["answerRegions"]:
        if box["page"] == template.page_number:
            x, y, w, h = np.rint(np.array(box["rectPt"])*300/72).astype(int)
            valid[y:y+h, x:x+w] = 0
    for sample in samples.values():
        valid[sample.window.roi] = 0
    # Erode by more than the radius of the entire search patch, not just its centre.
    safe = cv2.erode(valid, np.ones((33, 33), np.uint8))
    pts = cv2.goodFeaturesToTrack(ref[::4, ::4], 600, .02, 5, mask=safe[::4, ::4])
    return [] if pts is None else (pts.reshape(-1, 2).astype(int)*4).tolist()


def highlight_pixels(gray, threshold):
    """Spatial audit of the bright-paper branch; verify total against shared report."""
    mean = cv2.GaussianBlur(gray, (0, 0), sigmaX=max(5, min(gray.shape)/120))
    return (gray >= threshold) & (cv2.subtract(gray, mean) >= 12)


@lru_cache(maxsize=1)
def _expected_highlights(pixels, shape, threshold, version):
    # Only verified immutable first-print bytes, never the measured page.
    mask = highlight_pixels(np.frombuffer(pixels, np.uint8).reshape(shape), threshold)
    mask.setflags(write=False)
    return mask


def page_quality(gray, ref, measurement, profile):
    # Preserve the raw report, including excessive_glare. An independently measured
    # blank must itself trigger the dense-print response before attributing it to print.
    holds = []
    raw = measurement.page.quality
    expected = unexplained = None
    novel = float(np.mean((gray >= profile.glare_threshold) & (ref < profile.glare_threshold)))
    body = np.s_[460:-180, :]
    # Exclude the variable cover code; identities already checked separately.
    if measurement.page.page_number == 1:
        body = np.s_[780:-180, :]
    dark = ref[body] < 128
    lost = cv2.subtract(gray[body], ref[body]) >= 64
    loss = float(np.count_nonzero(lost & dark)/max(1, dark.sum()))
    if dark.sum() < 1000 or loss > .02:
        holds.append("page_print_visibility_loss")
    for issue in raw.issues:
        if issue.code == "excessive_glare":
            baseline = _expected_highlights(ref.tobytes(), ref.shape, profile.glare_threshold, PROFILE)
            actual = highlight_pixels(gray, profile.glare_threshold)
            expected = float(baseline.mean())
            unexplained = float(np.count_nonzero(actual & ~baseline)/max(1, actual.sum()))
            if (expected > profile.max_glare_fraction and novel <= profile.max_glare_fraction
                    and raw.metrics["paper_brightness_p60"] >= profile.glare_threshold-5
                    and round(actual.mean(), 6) == raw.metrics["glare_fraction"]
                    and not holds and unexplained <= profile.max_glare_fraction):
                continue
        holds.append(issue.code)
    return dict(legacy=[i.code for i in raw.issues], metrics=raw.metrics, expectedGlare=expected,
                newlySaturated=novel, unexplainedOfFlagged=unexplained, printLoss=loss, holds=tuple(holds))


def option_evidence(gray, ref, sample, stats, registration):
    w = sample.window
    src, base = gray[w.roi], ref[w.roi]
    paper = stats["backgroundMedian"]
    # Signed evidence is accumulated once. The compensated channel is a comparator,
    # not a replacement for the original image or an extra vote.
    delta = cv2.subtract(base, src)
    corrected = cv2.subtract(base, cv2.convertScaleAbs(src, alpha=255/max(paper, 1)))
    lightening = cv2.subtract(src, base)
    outline = w.ring & (base < 180)
    loss = float(lightening[outline].mean()) if outline.any() else 255.
    lost_print = int((lightening[w.interior | w.ring] >= 32).sum())
    visible = int(delta[w.interior].sum())
    kept = int(delta[sample.inner].sum())
    protected = visible-kept
    significant = int((delta[w.interior] >= 16).sum())
    white = w.interior & (base >= 180)
    support = float((corrected[white] >= 96).sum()/max(1, white.sum()))
    reasons = []
    if registration["uncertain"]:
        reasons.append("registration_uncertain")
    if loss > 2 or lost_print >= 4:
        reasons.append("visibility_loss")
    if stats["backgroundInkPx"] or paper < 200:
        reasons.append("contaminated_background")
    if stats["usablePx"] < 128 or stats["usablePct"] < 30 or stats["backgroundPx"] < 64:
        reasons.append("insufficient_usable_pixels")
    if visible >= 128 or significant:
        signal = "strong" if support >= .70 else "visible"
    else:
        signal = "quiet"
    # Do not count protected differences as trustworthy recovered strokes under
    # mismatch. Retain the unmodified pixels even when all attribution is uncertain.
    confirmed = 0 if reasons else int(delta[w.interior & (delta >= 16)].sum())
    return dict(**stats, protectedPx=int(sample.excluded.sum()), observable=visible,
                geometric=kept, protectedChange=protected, normalized=int(corrected[w.interior].sum()),
                retained=confirmed, uncertain=visible-confirmed, significantPx=significant,
                printLossPx=lost_print, ringLoss=loss, support=support, signal=signal,
                registration=registration, reliable=not reasons, reasons=tuple(reasons))

@dataclass(frozen=True)
class Assessment:
    holds: tuple
    quality: dict | None = None
    groups: tuple = ()
    profile: str = PROFILE


def assess(frame, issued, pack, blank):
    """In-process TEST_ONLY adapter. No endpoint or operational answer return type."""
    m = measure_registered(frame, issued, pack)
    if m.page is None:
        return Assessment(m.holds)
    code = issued["templateCode"]
    art = load_geometry(code, expected_revision=REVISIONS[code][0])
    n = m.page.page_number
    try:
        ref = reference(art, n, blank)
    except ValueError as exc:
        return Assessment((str(exc),))
    template = art.to_page_template(n)
    samples, profile = _samples(art, template, pack)
    gray = frame.canonical
    quality = page_quality(gray, ref, m, profile)
    points = landmarks(ref, art, template, samples)
    holds = (*quality["holds"], *(r.code for r in frame.read.reasons))
    groups = []
    for obs in m.page.observations:
        if obs.value is not None or "geometry_smoke_only" not in obs.review_codes:
            raise RuntimeError("synthetic restriction missing")
        field, raw = obs.field, obs.raw
        center = np.mean([o.center_px for o in field.options], axis=0)
        near = sorted(points, key=lambda p: (p[0]-center[0])**2+(p[1]-center[1])**2)[:4]
        shifts = [displacement(ref, gray, p) for p in near]
        error = max((d for d, _ in shifts), default=99.)
        score = min((c for _, c in shifts), default=-1.)
        registration = dict(points=near, maxPx=error, minCorrelation=score,
                            uncertain=len(near)<3 or error>.20 or score<.98)
        evidence = []
        for opt, item in zip(field.options, raw.bubbles, strict=True):
            key = field.field_id, opt.label
            row = option_evidence(gray, ref, samples[key], m.evidence[key], registration)
            row.update(option=opt.label, raw=item.status.value, fill=item.features.fill_score)
            if item.status == BubbleStatus.INVALID:
                row["reliable"] = False
                row["reasons"] += tuple(r.code for r in item.review_reasons)
                row["uncertain"], row["retained"] = row["observable"], 0
            row["effectiveReliable"] = row["reliable"] and not holds
            evidence.append(row)
        decision = decide(raw, evidence, holds)
        groups.append(dict(field=field.field_id, kind=field.kind, raw=raw.status.value,
                           originalCodes=obs.review_codes, decision=decision, evidence=evidence))
    return Assessment(holds, quality, tuple(groups))
