"""Phase 2B geometry contract tests; no live OSM route or bubble recognition."""

import copy
import hashlib
import json

import pytest

from src.reliable_omr.booklet.geometry import (
    GeometryValidationError,
    load_geometry,
    point_to_pixels,
    validate_geometry_file,
)

MATH = "BISE-SGD-MATRIC-MATH-34"
SCIENCE = "BISE-SGD-MATRIC-SCIENCE-26"


def test_both_layouts_are_immutable_digital_revisions_with_complete_counts():
    metrics = validate_geometry_file()
    assert metrics["layouts"][MATH]["pageCount"] == 34
    assert metrics["layouts"][SCIENCE]["pageCount"] == 26
    assert metrics["layouts"][MATH]["status"] == "digitally-measured"
    assert metrics["layouts"][SCIENCE]["status"] == "digitally-measured"
    assert metrics["layouts"][MATH]["physicalCalibration"] == "NOT_PERFORMED"
    assert metrics["layouts"][SCIENCE]["physicalCalibration"] == "NOT_PERFORMED"
    assert metrics["layouts"][MATH]["optionCount"] >= 96
    assert metrics["layouts"][SCIENCE]["optionCount"] >= 96


def test_math_page_eight_keeps_preprinted_upper_lower_question_ownership():
    artifact = load_geometry(MATH, expected_revision="pecta-sargodha-math-34@2.1.0")
    fields = artifact.page_fields(8)
    assert [
        field["logicalGroup"] for field in fields if field["kind"] == "romanTag"
    ] == ["Q2", "Q3"]


def test_science_uses_its_own_revision_and_page_roles():
    artifact = load_geometry(
        SCIENCE, expected_revision="pecta-sargodha-science-26@2.1.0"
    )
    assert artifact.revision == "pecta-sargodha-science-26@2.1.0"
    assert artifact.page_role(14) == "long-answer"
    assert artifact.page_role(26) == "rough-work"
    assert len([f for f in artifact.page_fields(14) if f["kind"] == "longNumber"]) == 1


def test_point_conversion_is_deterministic_at_supported_raster_resolutions():
    point = (379.2, 175.08)
    values = [point_to_pixels(point, dpi) for dpi in (150, 200, 300, 600)]
    assert values[0] == pytest.approx((789.5, 364.25))
    assert values[2] == pytest.approx((1579.5, 729.0))
    assert values[3][0] > values[2][0]


def test_revision_mismatch_fails_closed():
    with pytest.raises(GeometryValidationError, match="revision mismatch"):
        load_geometry(MATH, expected_revision="pecta-sargodha-math-34@1.0.0")


def test_unknown_template_does_not_fall_back_to_another_layout():
    with pytest.raises(GeometryValidationError, match="Unknown OSM template"):
        load_geometry("BISE-SGD-MATRIC-UNKNOWN-99")


def test_artifact_drift_is_detected(tmp_path):
    source = load_geometry(MATH, expected_revision="pecta-sargodha-math-34@2.1.0").data
    candidate = copy.deepcopy(source)
    candidate["layouts"][MATH]["fields"][0]["options"][0]["centerPt"][0] += 0.25
    path = tmp_path / "drift.json"
    path.write_text(json.dumps(candidate), encoding="utf-8")
    with pytest.raises(GeometryValidationError, match="digest"):
        validate_geometry_file(path)


def _candidate_with_recomputed_digest(source, mutate):
    candidate = copy.deepcopy(source)
    layout = candidate["layouts"][MATH]
    mutate(layout)
    layout["geometryDigest"] = None
    payload = json.dumps(layout, sort_keys=True, separators=(",", ":")).encode()
    layout["geometryDigest"] = hashlib.sha256(payload).hexdigest()
    return candidate


@pytest.mark.parametrize(
    ("message", "mutate"),
    [
        ("option labels", lambda layout: layout["fields"][0]["options"].pop()),
        (
            "page role",
            lambda layout: layout["fields"][0].update(pageRole="long-answer"),
        ),
        (
            "out-of-page",
            lambda layout: layout["fields"][0]["options"][0].update(centerPt=[0, 0]),
        ),
    ],
)
def test_invalid_geometry_is_rejected_with_explicit_error(tmp_path, message, mutate):
    candidate = _candidate_with_recomputed_digest(
        load_geometry(MATH, expected_revision="pecta-sargodha-math-34@2.1.0").data,
        mutate,
    )
    path = tmp_path / f"invalid-{message}.json"
    path.write_text(json.dumps(candidate), encoding="utf-8")
    with pytest.raises(GeometryValidationError):
        validate_geometry_file(path)


def test_generated_python_artifact_is_reproducible_byte_for_byte():
    from pathlib import Path

    path = (
        Path(__file__).parents[1]
        / "reliable_omr"
        / "booklet"
        / "layouts"
        / "osm_geometry_v2.json"
    )
    data = path.read_bytes()
    assert (
        hashlib.sha256(data).hexdigest()
        == "04afbf5fe794ba5e4d00d33a4294893e9a528b25829ea177089b54ae9b48efd2"
    )
    assert json.loads(data)["schemaVersion"] == "2.0"


REV = "pecta-sargodha-math-34@2.1.0"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda l: l["fields"].pop(),
        lambda l: l["fields"].append(l["fields"][0]),
        lambda l: l["fields"][0].update(page=3),
        lambda l: l["fields"][0].update(kind="unknown"),
        lambda l: l["fields"][0]["options"].reverse(),
        lambda l: l["fields"][0]["options"][1].update(label="0"),
        lambda l: l["fields"][0]["options"][0].update(centerPt=[float("nan"), 100]),
        lambda l: l["fields"][0]["options"][0]["measurement"].update(
            backgroundOuter=2.5
        ),
        lambda l: l["fields"][23]["options"].pop(),
        lambda l: l["fields"][0].update(slot=l["fields"][1]["slot"]),
        lambda l: l["fields"].reverse(),
        lambda l: l["page"].update(canonicalSizePx=[2480, 3507]),
        lambda l: l["regions"][0]["crosses"]["even"].pop(),
        lambda l: l["regions"][0]["crosses"]["odd"].__setitem__(
            2, l["regions"][0]["crosses"]["odd"][0]
        ),
        lambda l: l.update(artworkRevision="unreviewed"),
        lambda l: l["answerRegions"][0].update(rectPt=[0, 0, 1, 0]),
        lambda l: l["answerRegions"][0].update(tagFieldId="no-such-owner"),
    ],
)
def test_even_rehashed_invalid_revisions_are_rejected(tmp_path, mutate):
    candidate = _candidate_with_recomputed_digest(
        load_geometry(MATH, expected_revision=REV).data, mutate
    )
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(candidate))
    with pytest.raises(GeometryValidationError):
        validate_geometry_file(path)


def test_missing_revision_and_missing_digest_are_not_defaults(tmp_path):
    with pytest.raises(GeometryValidationError, match="revision"):
        load_geometry(MATH)
    data = load_geometry(MATH, expected_revision=REV).data
    del data["layouts"][MATH]["geometryDigest"]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data))
    with pytest.raises(GeometryValidationError, match="geometryDigest"):
        validate_geometry_file(path)


def test_sealed_layout_and_coordinate_round_trip():
    from src.reliable_omr.booklet.geometry import convert_point

    artifact = load_geometry(MATH, expected_revision=REV)
    with pytest.raises(TypeError):
        artifact.page_fields(8)[0]["options"][0]["centerPt"][0] = 0
    for unit in ("mm", "normalized", "canonical", "raster"):
        p = convert_point((210.1, 301.2), "points", unit, raster_size=(1724, 2431))
        assert convert_point(
            p, unit, "points", raster_size=(1724, 2431)
        ) == pytest.approx((210.1, 301.2))
    assert convert_point((0.5, 0.5), "normalized", "mm") == pytest.approx((105, 148.5))


def test_schema_validates_both_deployable_artifacts():
    from jsonschema import Draft202012Validator

    from src.reliable_omr.booklet.geometry import DEFAULT_GEOMETRY_PATH

    schema = json.loads(
        DEFAULT_GEOMETRY_PATH.with_name("OSM_GEOMETRY_SCHEMA_v2.json").read_bytes()
    )
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(
        json.loads(DEFAULT_GEOMETRY_PATH.read_bytes())
    )


def test_real_registration_rejects_swapped_frames_and_unbound_metadata():
    from dataclasses import replace

    pytest.importorskip("zxingcpp")
    from src.reliable_omr.booklet.reader import BookletPageReader
    from src.tests.booklet_pages import manifest, render_page

    art = load_geometry(MATH, expected_revision=REV)
    reader = BookletPageReader()
    issued = manifest(pages=34)["booklets"][0]
    issued.update(
        geometryRevision=REV,
        geometryDigest=art.layout["geometryDigest"],
        registrationRevision=reader.layout.version_tag,
        artworkRevision=art.layout["artworkRevision"],
    )
    for p in issued["pages"]:
        p["role"] = art.page_role(p["pageNumber"])
    a, b = [
        reader.read_registered_page(render_page(reader.layout, n), source_index=99)
        for n in (3, 8)
    ]
    assert a.verify(art, issued) < 1
    assert b.verify(art, issued) < 1
    for frame in [
        replace(a, read=b.read),
        replace(a, canonical=b.canonical),
        replace(a, canonical=a.canonical[:-1]),
        replace(a, source_sha256=b.source_sha256),
    ]:
        with pytest.raises(GeometryValidationError):
            frame.verify(art, issued)
    for key in (
        "geometryRevision",
        "registrationRevision",
        "geometryDigest",
        "artworkRevision",
        "bookletSerial",
        "testOnly",
    ):
        with pytest.raises(GeometryValidationError):
            a.verify(art, {**issued, key: None})
    for read in [
        replace(a.read, side="even"),
        replace(a.read, labels=b.read.labels),
        replace(
            a.read, registration=replace(a.read.registration, transform=[[0] * 3] * 3)
        ),
    ]:
        with pytest.raises(GeometryValidationError):
            type(a)._capture(a.canonical, read, a.canonical).verify(art, issued)
