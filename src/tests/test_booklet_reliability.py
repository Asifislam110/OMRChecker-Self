"""Pre-guard tests: no HTTP route, synthetic flag or ground truth can rescue a bad decision."""
from types import SimpleNamespace

import numpy as np
import pytest

from src.reliable_omr.booklet import reliability as r
from src.reliable_omr.types import MarkStatus, BubbleStatus


def decide(statuses, signals, status="filled", issues=()):
    items = [SimpleNamespace(option=str(i), status=BubbleStatus(s)) for i, s in enumerate(statuses)]
    raw = SimpleNamespace(status=MarkStatus(status), answer="0" if status=="filled" else None,
                          bubbles=items, review_reasons=[])
    return r.decide(raw, [{"signal": signal, "reasons": ()} for signal in signals], issues)


@pytest.mark.parametrize("statuses,signals,raw,expected", [
    (["filled","empty"], ["strong","quiet"], "filled", "SINGLE_CANDIDATE"),
    (["empty","empty"], ["quiet","quiet"], "empty", "BLANK_CANDIDATE"),
    (["filled","filled"], ["strong","strong"], "multiple", "MULTIPLE_MARKS"),
    (["filled","ambiguous"], ["strong","visible"], "filled", "AMBIGUOUS_COMPETITOR"),
    (["filled","empty","empty"], ["strong","quiet","visible"], "filled", "AMBIGUOUS_COMPETITOR"),
    (["filled","invalid"], ["strong","quiet"], "filled", "INVALID_COMPETITOR"),
    (["ambiguous","ambiguous"], ["visible","visible"], "ambiguous", "AMBIGUOUS_COMPETITOR"),
    (["filled","filled"], ["visible","visible"], "multiple", "AMBIGUOUS_COMPETITOR"),
    (["empty","empty"], ["visible","quiet"], "empty", "INSUFFICIENT_OBSERVABLE_EVIDENCE"),
    (["filled","empty"], ["visible","quiet"], "filled", "INSUFFICIENT_OBSERVABLE_EVIDENCE"),
    (["filled","empty"], ["quiet","quiet"], "filled", "INSUFFICIENT_OBSERVABLE_EVIDENCE"),
])
def test_before_guard(statuses, signals, raw, expected):
    d = decide(statuses, signals, raw)
    assert d.state == expected
    assert d.position == (0 if expected=="SINGLE_CANDIDATE" else None)
    assert d.value is None


@pytest.mark.parametrize("code", ["invalid_registration", "image_blurred", "visibility_loss",
                                  "contaminated_background", "excessive_glare", "unknown_issue"])
def test_holds_cannot_select(code):
    d = decide(["filled","empty"], ["strong","quiet"], issues=(code,))
    assert d.state == "QUALITY_HOLD" and code in d.reasons and d.position is d.value is None


def test_missing_competitor():
    assert decide(["filled","empty"], ["strong"]).state == "QUALITY_HOLD"


def test_independent_alignment():
    rng = np.random.default_rng(5)
    ref = rng.integers(0, 255, (80, 80), np.uint8)
    assert r.displacement(ref, ref, (40, 40))[0] < .01
    assert r.displacement(ref, np.roll(ref, 1, axis=1), (40, 40))[0] > .9


def test_bad_reference_rejected():
    from src.reliable_omr.booklet.measurement import BLANKS, load_geometry, REVISIONS
    code = next(iter(BLANKS))
    art = load_geometry(code, expected_revision=REVISIONS[code][0])
    with pytest.raises(ValueError, match="incompatible_blank_reference"):
        r.reference(art, 3, np.ones((3508, 2480), np.uint8))
    with pytest.raises(ValueError, match="missing_blank_reference"):
        r.reference(art, 3, None)
