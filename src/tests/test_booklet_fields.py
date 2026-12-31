"""Synthetic pixel fixtures only. No board geometry or fitted calibration."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier, local
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from src.reliable_omr import bubbles, quality
from src.reliable_omr.booklet.contracts import (
    BookletPageRead, PageIdentity, PageReadStatus, RegistrationDiagnostics, notice,
)
from src.reliable_omr.booklet.fields import (
    Calibration, Field, Option, PageTemplate, observe_fields,
)
from src.reliable_omr.booklet.layout import CORNERS
from src.reliable_omr.definition import load_sheet_definition
from src.reliable_omr.recognizer import ReliableOMRRecognizer
from src.reliable_omr.test_sheet import cycling_answers, generate_canonical_test_sheet
from src.reliable_omr.types import result_to_dict


def field(kind="mcq", radius=12, y=70):
    labels = "0123456789" if kind.endswith("Digit") else "ABCD"
    options = tuple(Option(label, (55 + i * 58, y), radius) for i, label in enumerate(labels))
    return Field("test-" + kind, kind, "1", options)


def fixture(marks=(0,), fields=None, fill=0):
    size = (650, 330)
    template = PageTemplate("fixture@1", "rev1", 3, "synthetic", size, fields or (field(),))
    profile = Calibration("fixture@1", "rev1", "fixture-v1", .55, .75, 1.1, 1.2, 1.65,
                          .09, .4, .55, .1, 180, 1, .15, 250)
    registration = RegistrationDiagnostics(
        "four_cross_homography", list(size), list(size),
        dict(zip(CORNERS, ([5, 5], [644, 5], [644, 324], [5, 324]))),
    )
    page = BookletPageRead(
        1, "fixture@1", PageReadStatus.READ, PageIdentity("1", "000000012", 3, "test"),
        "odd", registration, [], [], [], [], [], 0,
    )
    gray = np.full(size[::-1], 255, np.uint8)
    for group in template.fields:
        for index, option in enumerate(group.options):
            cv2.circle(gray, option.center_px, option.radius_px, 0, 2)
            if index in marks:
                cv2.circle(gray, option.center_px, int(.7 * option.radius_px), fill, -1)
    return gray, page, template, profile


@pytest.mark.parametrize("marks,ink,state,value", [
    ((2,), 0, "filled", "C"), ((), 0, "empty", None),
    ((0, 3), 0, "multiple", None), ((1,), 185, "ambiguous", None),
])
def test_raw_and_nullable_observation(marks, ink, state, value):
    result = observe_fields(*fixture(marks, fill=ink))
    item = result_to_dict(result)["observations"][0]
    assert item["raw"]["status"] == state
    assert item["value"] == value
    assert item["raw"]["bubbles"][0]["features"]["ring_darkness"] > 0
    assert bool(item["review_codes"]) == (state in ("multiple", "ambiguous"))
    assert result.processing_version and result.calibration_version == "fixture-v1"


@pytest.mark.parametrize("kind", ["rollDigit", "paperCodeDigit", "romanTag", "longNumber", "longPart"])
def test_field_types_sizes_and_locations(kind):
    args = fixture(fields=(field(), field(kind, radius=20, y=230)))
    with patch.object(quality, "assess_input_quality", wraps=quality.assess_input_quality) as check:
        result = observe_fields(*args)
        check.assert_called_once()
    assert [o.value for o in result.observations] == ["A", "0" if kind.endswith("Digit") else "A"]
    assert result.observations[1].field.kind == kind
    assert result.observations[1].raw.bubbles[0].center_px[1] == 230


@pytest.mark.parametrize("change", [
    {"ring_inner_ratio": .1}, {"ring_outer_ratio": 1.01, "ring_inner_ratio": .99},
    {"background_outer_ratio": float("nan")}, {"min_top_margin": 0},
    {"multiple_score_min": .99}, {"min_blur_variance": -1}, {"template_revision": "other"},
])
def test_invalid_profiles(change):
    gray, page, template, profile = fixture()
    with pytest.raises(ValueError, match="calibration|Calibration|mask"):
        observe_fields(gray, page, template, replace(profile, **change))


def test_no_fallback_and_registration_gate():
    gray, page, template, profile = fixture()
    for args in (
        (gray, page, None, profile), (gray, page, template, None),
        (gray, page, replace(template, fields=()), profile),
        (gray, page, replace(template, layout_version="school@1"), profile),
        (gray, page, replace(template, page_number=4), profile),
        (gray, replace(page, status=PageReadStatus.HOLD), template, profile),
        (gray, replace(page, identity=None), template, profile),
        (gray, replace(page, registration=replace(page.registration, method="aruco")), template, profile),
        (gray, replace(page, registration=replace(page.registration, cross_centres_px={})), template, profile),
        (gray[:-1], page, template, profile), (gray.astype(float), page, template, profile),
    ):
        with pytest.raises(ValueError):
            observe_fields(*args)


def test_bad_geometry_rejected_before_any_measurement():
    gray, page, template, profile = fixture()
    group = field()
    a, b, c, d = group.options
    for bad in (replace(group, kind="unknown"), replace(group, options=(a, b, c)),
                replace(group, options=(a, a, c, d)), field(y=2), field(radius=-1),
                replace(group, options=(a, replace(b, center_px=a.center_px), c, d)),
                replace(group, options=(a, b, c, replace(d, center_px=(10, float("inf")))))):
        with patch.object(bubbles, "extract_bubble_features") as measure, pytest.raises(ValueError):
            observe_fields(gray, page, replace(template, fields=(bad,)), profile)
        measure.assert_not_called()


def test_quality_or_page_notice_suppresses_even_a_definite_mark():
    gray, page, template, profile = fixture()
    poor = observe_fields(gray, page, template, replace(profile, min_blur_variance=1e8))
    obs = poor.observations[0]
    assert obs.raw.answer == "A" and obs.value is None and "image_blurred" in obs.review_codes
    page.reasons.append(notice("check_page", "Review", "page"))
    held = observe_fields(gray, page, template, profile).observations[0]
    assert held.value is None and "check_page" in held.review_codes


def school():
    image = generate_canonical_test_sheet(answers=cycling_answers(), roll_number="00012345")
    result = ReliableOMRRecognizer(include_rectified_image=False).recognize_image(image)
    assert result.roll_number == "00012345" and result.status.value == "accepted"
    assert [q.answer for q in result.questions[:4]] == list("ABCD")
    return result


def test_both_paths_call_the_same_real_functions():
    with patch.object(bubbles, "extract_bubble_features", wraps=bubbles.extract_bubble_features) as measure, \
            patch.object(bubbles, "classify_bubble", wraps=bubbles.classify_bubble) as classify, \
            patch.object(bubbles, "resolve_mark_group", wraps=bubbles.resolve_mark_group) as resolve:
        result = school()
        groups = result.questions + result.roll_columns
        assert measure.call_count == classify.call_count == sum(len(q.bubbles) for q in groups) > 4
        assert resolve.call_count == len(groups)
        for spy in (measure, classify, resolve):
            spy.reset_mock()
        assert observe_fields(*fixture()).observations[0].value == "A"
        assert measure.call_count == classify.call_count == 4
        resolve.assert_called_once()


def test_concurrent_requests_do_not_share_configuration():
    before = load_sheet_definition()
    gray, page, template, profile = fixture()
    strict = replace(profile, version="strict", min_short_edge_px=500)
    # Synchronize inside the real measurement boundary, not just at submit().
    barrier, entered = Barrier(3), local()
    measure = bubbles.extract_bubble_features

    def concurrent_measure(*args, **kwargs):
        if not getattr(entered, "started", False):
            entered.started = True
            barrier.wait(timeout=20)
        return measure(*args, **kwargs)

    with patch.object(bubbles, "extract_bubble_features", concurrent_measure), ThreadPoolExecutor(max_workers=3) as pool:
        normal = pool.submit(observe_fields, gray.copy(), page, template, profile)
        other = pool.submit(observe_fields, gray.copy(), page, template, strict)
        existing = pool.submit(school)
        assert normal.result().observations[0].value == "A"
        assert other.result().observations[0].value is None
        assert other.result().calibration_version == "strict"
        assert existing.result().roll_number == "00012345"
    assert load_sheet_definition() == before
    assert observe_fields(gray, page, template, profile) == normal.result()


def test_unusable_competitor_is_not_silently_dropped():
    measure = bubbles.extract_bubble_features

    def clipped(gray, center, radius, classification):
        features = measure(gray, center, radius, classification)
        return replace(features, valid_pixel_fraction=0) if center == (113, 70) else features

    with patch.object(bubbles, "extract_bubble_features", clipped):
        obs = observe_fields(*fixture()).observations[0]
    assert obs.raw.answer == "A" and obs.value is None
    assert "invalid_bubble_region" in obs.review_codes


def test_corrupt_registration_coordinates_refused():
    gray, page, template, profile = fixture()
    page.registration.cross_centres_px["top_left"] = [float("nan"), 2]
    with pytest.raises(ValueError, match="registered"):
        observe_fields(gray, page, template, profile)
