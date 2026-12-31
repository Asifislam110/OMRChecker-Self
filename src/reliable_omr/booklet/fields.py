"""Offline field observations on an already registered grayscale booklet page.

No default template or calibration. The identity reader does not call this
adapter. Geometry is in its canonical pixel frame, not school millimetres.
"""

from dataclasses import asdict, dataclass
from math import ceil, dist, floor, isfinite
from typing import Optional, Tuple

import numpy as np

from src.reliable_omr import bubbles, quality
from src.reliable_omr.booklet.contracts import BookletPageRead, PageReadStatus
from src.reliable_omr.booklet.layout import CORNERS
from src.reliable_omr.types import BubbleStatus, MarkStatus, QualityReport, QuestionResult, ReviewReason


@dataclass(frozen=True)
class Option:
    label: str
    center_px: Tuple[float, float]
    radius_px: float


@dataclass(frozen=True)
class Field:
    field_id: str
    kind: str
    slot: str
    options: Tuple[Option, ...]


@dataclass(frozen=True)
class PageTemplate:
    layout_version: str  # BookletLayout.version_tag (id@version)
    revision: str
    page_number: int
    role: str
    size_px: Tuple[int, int]
    fields: Tuple[Field, ...]
    synthetic_only: bool = False


@dataclass(frozen=True)
class Calibration:
    layout_version: str
    template_revision: str
    version: str
    inner_radius_ratio: float
    ring_inner_ratio: float
    ring_outer_ratio: float
    background_inner_ratio: float
    background_outer_ratio: float
    empty_score_max: float
    multiple_score_min: float
    filled_score_min: float
    min_top_margin: float
    min_short_edge_px: int
    min_blur_variance: float
    max_glare_fraction: float
    glare_threshold: int


@dataclass(frozen=True)
class Observation:
    field: Field
    raw: QuestionResult
    value: Optional[str]
    review_codes: Tuple[str, ...]


@dataclass(frozen=True)
class PageObservations:
    layout_version: str
    template_revision: str
    page_number: int
    role: str
    calibration_version: str
    quality: QualityReport
    observations: Tuple[Observation, ...]
    processing_version: str = "osm-fields-2a.1"


def _finite(value):
    return type(value) in (int, float) and isfinite(value)


def _named(value):
    return isinstance(value, str) and bool(value.strip())


def _validate_profile(profile, template):
    if not isinstance(profile, Calibration) or not _named(profile.version):
        raise ValueError("Missing booklet calibration")
    if (profile.layout_version, profile.template_revision) != (
        template.layout_version, template.revision
    ):
        raise ValueError("Calibration does not match template")
    if template.synthetic_only and profile.version != "SYNTHETIC_ONLY":
        raise ValueError("Unreleased geometry requires synthetic-only calibration")
    c = asdict(profile)
    if not all(_finite(v) for k, v in c.items() if k not in (
        "layout_version", "template_revision", "version"
    )) or not (
        0 < profile.inner_radius_ratio < profile.ring_inner_ratio < 1
        < profile.ring_outer_ratio < profile.background_inner_ratio
        < profile.background_outer_ratio
        and 0 <= profile.empty_score_max < profile.multiple_score_min
        <= profile.filled_score_min < 1
        and 0 < profile.min_top_margin <= 1
        and profile.min_short_edge_px > 0 and profile.min_blur_variance > 0
        and 0 <= profile.max_glare_fraction <= 1
        and 0 < profile.glare_threshold <= 255
    ):
        raise ValueError("Invalid booklet calibration or masks")
    return c


def _validate_geometry(template, profile):
    width, height = template.size_px
    seen_ids, seen_slots, regions = set(), set(), []
    for field in template.fields:
        if not isinstance(field, Field) or field.kind not in (
            "mcq", "rollDigit", "paperCodeDigit", "romanTag", "longNumber", "longPart",
            "examPart", "session", "shift", "examinerDigit"
        ):
            raise ValueError("Unknown booklet field")
        if (not _named(field.field_id) or not _named(field.slot)
                or field.field_id in seen_ids or (field.kind, field.slot) in seen_slots
                or not isinstance(field.options, tuple) or not 2 <= len(field.options) <= 32):
            raise ValueError("Invalid or duplicate field")
        seen_ids.add(field.field_id)
        seen_slots.add((field.kind, field.slot))
        labels = set()
        for opt in field.options:
            if (not isinstance(opt, Option) or not _named(opt.label) or opt.label in labels
                    or not isinstance(opt.center_px, tuple) or len(opt.center_px) != 2
                    or not all(map(_finite, opt.center_px)) or not _finite(opt.radius_px)):
                raise ValueError("Invalid option")
            labels.add(opt.label)
            radius = opt.radius_px
            # Require populated inner, ring and background masks, and the
            # entire neighbourhood used by extract_bubble_features.
            if (radius * min(profile.inner_radius_ratio,
                             profile.ring_outer_ratio - profile.ring_inner_ratio,
                             profile.background_outer_ratio - profile.background_inner_ratio) < 1
                    or radius * profile.background_outer_ratio > 256):
                raise ValueError("Unsupported measurement mask")
            extent = ceil(radius * profile.background_outer_ratio) + 1
            x, y = map(floor, opt.center_px)
            if not (extent <= x < width - extent and extent <= y < height - extent):
                raise ValueError("Incomplete bubble region")
            if any(dist(opt.center_px, other.center_px) < radius + other.radius_px
                   for other in regions):
                raise ValueError("Overlapping bubbles")
            regions.append(opt)
        if field.kind in ("rollDigit", "paperCodeDigit", "examinerDigit") and labels != set("0123456789"):
            raise ValueError("Incomplete digit column")
        if field.kind == "mcq" and labels != set("ABCD"):
            raise ValueError("Incomplete MCQ")


def _complete_crosses(registration):
    points = registration.cross_centres_px
    if not isinstance(points, dict) or set(points) != set(CORNERS):
        return False
    size = registration.source_size_px
    if not isinstance(size, (list, tuple)) or len(size) != 2 or not all(map(_finite, size)):
        return False
    return all(
        isinstance(point, (list, tuple)) and len(point) == 2
        and all(_finite(v) and 0 <= v < limit for v, limit in zip(point, size))
        for point in points.values()
    ) and len({tuple(point) for point in points.values()}) == 4


def observe_fields(gray: np.ndarray, page: BookletPageRead, template: PageTemplate,
                   profile: Calibration) -> PageObservations:
    """Reject unsafe inputs before measurement; keep uncertain evidence, not guesses."""
    return _observe_fields(gray, page, template, profile)


def _observe_fields(gray, page, template, profile, samples=None, invalid=None):
    if samples is not None and not template.synthetic_only:
        raise ValueError("incompatible_measurement_mask")
    if (not isinstance(template, PageTemplate) or not _named(template.layout_version)
            or not all(map(_named, template.layout_version.split("@")))
            or template.layout_version.count("@") != 1
            or not _named(template.revision) or not _named(template.role)
            or type(template.page_number) is not int or template.page_number < 1
            or not isinstance(template.fields, tuple) or not 1 <= len(template.fields) <= 128):
        raise ValueError("Missing or invalid booklet template")
    if (not isinstance(gray, np.ndarray) or gray.ndim != 2 or gray.dtype != np.uint8
            or not gray.size or gray.shape[::-1] != template.size_px):
        raise ValueError("Expected a complete canonical grayscale page")
    if (not isinstance(page, BookletPageRead) or page.status != PageReadStatus.READ
            or page.identity is None or page.identity.page_number != template.page_number
            or page.side != ("odd" if template.page_number % 2 else "even")
            or page.layout_version != template.layout_version or page.registration is None
            or page.registration.method != "four_cross_homography"
            or page.registration.canonical_size_px != list(template.size_px)
            or not _complete_crosses(page.registration)
            or any(reason.severity == "error" for reason in page.reasons)):
        raise ValueError("Expected a matching registered booklet page")
    classification = _validate_profile(profile, template)
    _validate_geometry(template, profile)
    report = quality.assess_input_quality(gray, {"quality": {
        "min_short_edge_px": {"scanner": profile.min_short_edge_px},
        "min_blur_variance": {"scanner": profile.min_blur_variance},
        "max_glare_fraction": profile.max_glare_fraction,
        "glare_threshold": profile.glare_threshold,
    }}, "scanner")
    holds = [issue.code for issue in report.issues] + [r.code for r in page.reasons]
    if template.synthetic_only:
        holds.append("geometry_smoke_only")
    observations = []
    for field in template.fields:
        measured = []
        field_holds = []
        for opt in field.options:
            key = (field.field_id, opt.label)
            kwargs = {} if samples is None else {"sample": samples[key]}
            features = bubbles.extract_bubble_features(
                gray, opt.center_px, opt.radius_px, classification, **kwargs
            )
            measured.append(bubbles.classify_bubble(
                opt.label, opt.center_px, opt.radius_px, features, classification
            ))
            if invalid and key in invalid:
                field_holds.append(invalid[key])
                item = measured[-1]
                item.status, item.confidence = BubbleStatus.INVALID, 0.0
                item.review_reasons.append(ReviewReason(
                    invalid[key], "Unreliable measurement", f"bubble:{opt.label}", "error"
                ))
        raw = bubbles.resolve_mark_group(field.field_id, measured, classification)
        codes = tuple(holds + list(dict.fromkeys(field_holds)) + [r.code for r in raw.review_reasons])
        # A partial group must never win by dropping a damaged competitor.
        if any(item.status == BubbleStatus.INVALID for item in measured):
            codes += ("invalid_bubble_region",)
            if samples is not None:
                raw.status, raw.answer, raw.selected_options, raw.confidence = MarkStatus.INVALID, None, [], 0.0
        value = raw.answer if raw.status == MarkStatus.FILLED and report.passed and not codes else None
        observations.append(Observation(field, raw, value, codes))
    return PageObservations(template.layout_version, template.revision, template.page_number,
                            template.role, profile.version, report, tuple(observations),
                            "osm-measurement-2b1.1" if samples is not None else "osm-fields-2a.1")
