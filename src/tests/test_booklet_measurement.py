"""Offline only. Synthetic frames; the HTTP and School contracts have no mask input."""
from dataclasses import asdict, replace
import hashlib
import json
from unittest.mock import patch
import zlib

import numpy as np
import pytest

from src.reliable_omr import bubbles
from src.reliable_omr.booklet import measurement as m
from src.reliable_omr.booklet.reader import BookletPageReader
from src.reliable_omr.booklet.registered import RegisteredPage
from src.reliable_omr.sampling import normalized_window
from src.reliable_omr.types import BubbleStatus, MarkStatus
from src.tests.booklet_pages import manifest, render_page

MATH, SCIENCE = m.BLANKS


def payload(code=MATH):
    return (m.MASK_DIR / (code + ".mask")).read_bytes()


def geometry(code=MATH):
    return m.load_geometry(code, expected_revision=m.REVISIONS[code][0])


@pytest.fixture(scope="module")
def book():
    art = geometry()
    issued = manifest(pages=34)["booklets"][0]
    issued.update(geometryRevision=art.revision, geometryDigest=art.layout["geometryDigest"],
                  artworkRevision=art.layout["artworkRevision"],
                  registrationRevision=art.layout["registrationRevision"])
    for p in issued["pages"]:
        p["role"] = art.page_role(p["pageNumber"])
    reader = BookletPageReader()
    frame = reader.read_registered_page(render_page(reader.layout, 3))
    frame.verify(art, issued)
    return frame, issued


@pytest.mark.parametrize("key,value,hold", [
    ("templateCode", None, "template_unavailable"),
    ("geometryRevision", "previous", "unknown_layout_revision"),
    ("geometryDigest", None, "missing_geometry"),
    ("geometryDigest", "wrong", "geometry_digest_mismatch"),
    ("artworkRevision", "wrong", "template_artwork_mismatch"),
    ("testOnly", False, "invalid_registration"),
    ("registrationRevision", None, "invalid_registration"),
])
def test_identity_holds(book, key, value, hold):
    frame, issued = book
    result = m.measure_registered(frame, {**issued, key: value}, payload())
    assert result.holds == (hold,) and result.page is None


def test_missing_geometry_and_bad_frame(book, tmp_path):
    frame, issued = book
    data = payload()
    for path in (None, tmp_path / "missing"):
        assert m.measure_registered(frame, issued, data, geometry_path=path).holds == ("missing_geometry",)
    for bad in (None, replace(frame, canonical=frame.canonical[:-1]), replace(frame, seal="bad")):
        assert "invalid_registration" in m.measure_registered(bad, issued, data).holds


@pytest.mark.parametrize("amount", [1, 100])
def test_excessive_registration(book, amount):
    frame, issued = book
    t = np.array(frame.read.registration.transform)
    t[0, 2] += amount
    read = replace(frame.read, registration=replace(frame.read.registration, transform=t.tolist()))
    bad = RegisteredPage._capture(frame.canonical, read, frame.canonical)
    assert m.measure_registered(bad, issued, payload()).holds == ("registration_landmark_mismatch",)


@pytest.mark.parametrize("corruption", ["missing", "truncated", "other-layout", "flipped", "option"])
def test_no_mask_fallback(book, corruption):
    frame, issued = book
    data = payload()
    if corruption == "option":
        pack = json.loads(zlib.decompress(data))
        column = next(iter(pack["pages"]["3"].values()))
        a, b = list(column)[:2]
        column[a], column[b] = column[b], column[a]
        data = zlib.compress(json.dumps(pack).encode())
    else:
        data = {"missing": None, "truncated": data[:-1], "other-layout": payload(SCIENCE),
                "flipped": bytes([data[0] ^ 1]) + data[1:]}[corruption]
    with patch.object(bubbles, "classify_bubble", side_effect=AssertionError):
        r = m.measure_registered(frame, issued, data)
    assert r.page is None and r.holds == (("missing_measurement_mask" if not data else "mask_digest_mismatch"),)


@pytest.mark.parametrize("member", ["profile", "template", "revision", "geometry", "artwork",
                                    "blankPdf", "coordinates", "size", "dpi", "frame"])
def test_even_repacked_incompatible_binding_is_held(monkeypatch, member):
    art = geometry()
    pack = json.loads(zlib.decompress(payload()))
    pack["binding"][member] = "foreign"
    data = zlib.compress(json.dumps(pack).encode())
    monkeypatch.setitem(m.PACKS, MATH, hashlib.sha256(data).hexdigest())
    with pytest.raises(ValueError, match="incompatible_measurement_mask"):
        m._samples(art, art.to_page_template(1), data)


@pytest.mark.parametrize("code,fields,options,ellipses", [(MATH, 84, 547, 245), (SCIENCE, 68, 455, 153)])
def test_all_sample_pixels_and_ellipse_axes(code, fields, options, ellipses):
    art = geometry(code)
    seen = set()
    count = 0
    for n in {f["page"] for f in art.layout["fields"]}:
        template = art.to_page_template(n)
        samples, _ = m._samples(art, template, payload(code))
        occupied = np.zeros(template.size_px[::-1], bool)
        for field in art.page_fields(n):
            for opt in field["options"]:
                key = field["fieldId"], opt["label"]
                assert key not in seen
                seen.add(key)
                s = samples[key]
                w = s.window
                count += opt["shape"] == "ellipse"
                x, y = np.array(opt["centerPt"]) * 300 / 72 - .5
                rx, ry = np.array([opt["widthPt"], opt["heightPt"]]) * 300 / 144
                yy, xx = np.ogrid[w.roi]
                q = (xx-x)**2 / rx**2 + (yy-y)**2 / ry**2
                assert np.array_equal(w.background, (q >= 1.1**2) & (q <= 1.18**2))
                assert np.array_equal(w.interior, q <= .55**2)
                assert not (occupied[w.roi] & w.footprint).any()
                occupied[w.roi] |= w.footprint
                assert not (s.inner & (s.excluded | w.ring | w.background)).any()
                assert s.inner.sum() >= 128 and s.inner.sum() / w.interior.sum() >= .30
                assert s.excluded.any() and w.background.sum() >= 64
    assert (len({k[0] for k in seen}), len(seen), count) == (fields, options, ellipses)


def test_clipped_or_overlapping_footprints():
    art = geometry()
    t = art.to_page_template(1)
    a, b, *rest = t.fields[0].options
    for center, reason in [((1, 1), "bubble_roi_clipped"), (a.center_px, "overlapping_measurement_regions")]:
        f = replace(t.fields[0], options=(a, replace(b, center_px=center), *rest))
        with pytest.raises(ValueError, match=reason):
            list(m.windows(art, replace(t, fields=(f, *t.fields[1:]))))


@pytest.mark.parametrize("field,value", [("usablePx", 127), ("usablePct", 29.9), ("backgroundPx", 63)])
def test_minimum_sample(field, value):
    stats = dict(usablePx=300, usablePct=50, backgroundPx=80)
    stats[field] = value
    assert m._check_evidence(stats) == "insufficient_usable_pixels"


def test_competitor_and_protected_stroke_do_not_disappear(book):
    frame, issued = book
    art = geometry()
    template = art.to_page_template(3)
    samples, profile = m._samples(art, template, payload())
    gray = frame.canonical.copy()
    for s in samples.values():
        crop = gray[s.window.roi]
        crop[s.window.ring] = 0
        crop[s.excluded] = s.blank_excluded
    first, second = [f for f in template.fields if f.kind == "mcq"][:2]
    def sample(f, i):
        return samples[f.field_id, f.options[i].label]
    a, b, c = sample(first, 0), sample(first, 1), sample(second, 0)
    gray[a.window.roi][a.inner] = 0
    gray[b.window.roi][b.window.background] = 0
    gray[c.window.roi][c.excluded] = 0
    synthetic = RegisteredPage._capture(gray, frame.read, gray)
    with (patch.object(bubbles, "extract_bubble_features", wraps=bubbles.extract_bubble_features) as extract,
          patch.object(bubbles, "classify_bubble", wraps=bubbles.classify_bubble) as classify,
          patch.object(bubbles, "resolve_mark_group", wraps=bubbles.resolve_mark_group) as resolve):
        result = m.measure_registered(synthetic, issued, payload())
    assert extract.call_count == classify.call_count == len(samples)
    assert resolve.call_count == len(template.fields)
    observations = {o.field.field_id: o for o in result.page.observations}
    bad = observations[first.field_id]
    assert bad.raw.bubbles[0].status == BubbleStatus.FILLED
    assert bad.raw.bubbles[1].status == BubbleStatus.INVALID
    assert bad.raw.answer is None and bad.raw.status == MarkStatus.INVALID
    assert {"invalid_bubble_region", "contaminated_background"} <= set(bad.review_codes)
    assert "protected_ink_uncertain" in observations[second.field_id].review_codes
    assert all(o.value is None for o in observations.values())
    assert not gray.flags.writeable
    assert bubbles.extract_bubble_features(gray, first.options[0].center_px,
                                          first.options[0].radius_px, asdict(profile),
                                          sample=a).inner_darkness == 1.0


def test_elliptical_tips_are_sampled_not_the_outline():
    w = normalized_window((120, 120), (60, 60), (20, 32), (.55, .82, 1.06, 1.1, 1.18))
    assert w.interior[60+16-w.roi[0].start, 60-w.roi[1].start]
    assert not w.interior[60-w.roi[0].start, 60+16-w.roi[1].start]
    assert w.background[60+36-w.roi[0].start, 60-w.roi[1].start]

