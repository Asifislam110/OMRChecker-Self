"""Versioned OSM Phase 2B geometry loading and validation.

This module is deliberately separate from :mod:`booklet.reader`: identity and
registration remain usable without field geometry, and no geometry is enabled
on ``/osm/read``.  The JSON artifact is immutable and is converted to the
existing Phase 2A ``PageTemplate``/``Field``/``Option`` contracts only when a
caller explicitly asks for a page template.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import hypot, isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Any

from src.reliable_omr.booklet.fields import Field, Option, PageTemplate

DEFAULT_GEOMETRY_PATH = Path(__file__).with_name("layouts") / "osm_geometry_v2.json"
# Explicit, reviewed release manifest. Re-hashing an edited layout is not approval.
REVISIONS = {
    "BISE-SGD-MATRIC-MATH-34": (
        "pecta-sargodha-math-34@2.1.0",
        "eac7b35401dbb216b4b7d29bc2068206a63a5dee92d5ca57f05eebf895b24a49",
    ),
    "BISE-SGD-MATRIC-SCIENCE-26": (
        "pecta-sargodha-science-26@2.1.0",
        "20b4057411a29bb335caf619ceb018ae20ce6578113f08b1477a73ef1c11a8f6",
    ),
}


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(map(_freeze, value))
    return value


class GeometryValidationError(ValueError):
    """Raised when an OSM geometry artifact is malformed or unsafe."""


@dataclass(frozen=True)
class GeometryArtifact:
    """A validated immutable geometry artifact."""

    _source: bytes
    layout: Mapping[str, Any]

    @property
    def data(self):
        """Detached JSON for tooling. Cannot mutate the loaded revision."""
        return json.loads(self._source)

    @property
    def template_id(self) -> str:
        return str(self.layout["templateId"])

    @property
    def layout_id(self) -> str:
        return str(self.layout["layoutId"])

    @property
    def layout_version(self) -> str:
        return str(self.layout["layoutVersion"])

    @property
    def revision(self) -> str:
        return f"{self.layout_id}@{self.layout_version}"

    @property
    def page_size_px(self) -> tuple[int, int]:
        size = self.layout["page"]["canonicalSizePx"]
        return int(size[0]), int(size[1])

    def page_role(self, page_number: int) -> str:
        try:
            return str(self.layout["page"]["pageRoles"][str(page_number)])
        except (KeyError, TypeError):
            raise GeometryValidationError(
                f"Unknown page {page_number} in {self.template_id}"
            )

    def page_fields(self, page_number: int) -> tuple[Mapping[str, Any], ...]:
        return tuple(
            field for field in self.layout["fields"] if field["page"] == page_number
        )

    def to_page_template(self, page_number: int) -> PageTemplate:
        """Convert one explicitly selected page into the Phase 2A contract."""

        fields = []
        for raw in self.page_fields(page_number):
            options = tuple(
                Option(
                    label=str(option["label"]),
                    center_px=_point_to_px(option["centerPt"], self.layout),
                    radius_px=_radius_to_px(option["radiusPt"], self.layout),
                )
                for option in raw["options"]
            )
            fields.append(
                Field(
                    field_id=str(raw["fieldId"]),
                    kind=str(raw["kind"]),
                    slot=str(raw["slot"]),
                    options=options,
                )
            )
        if not fields:
            raise GeometryValidationError(f"Page {page_number} has no field geometry")
        return PageTemplate(
            layout_version=self.layout["registrationRevision"],
            revision=self.revision,
            page_number=page_number,
            role=self.page_role(page_number),
            size_px=self.page_size_px,
            fields=tuple(fields),
            synthetic_only=True,
        )


def load_geometry(
    template_id: str,
    source: str | Path | None = None,
    expected_revision: str | None = None,
) -> GeometryArtifact:
    """Load and validate one layout; never fall back to another layout."""

    path = Path(source) if source is not None else DEFAULT_GEOMETRY_PATH
    try:
        content = path.read_bytes()
        data = json.loads(content)
    except (OSError, json.JSONDecodeError) as exc:
        raise GeometryValidationError(
            f"Cannot read geometry artifact {path}: {exc}"
        ) from exc
    if (
        not isinstance(data, dict)
        or data.get("schemaVersion") != "2.0"
        or data.get("workflow") != "OSM"
    ):
        raise GeometryValidationError("Unsupported OSM geometry schema")
    layouts = data.get("layouts")
    if not isinstance(layouts, dict) or template_id not in layouts:
        raise GeometryValidationError(f"Unknown OSM template {template_id}")
    layout = layouts[template_id]
    if not isinstance(layout, dict):
        raise GeometryValidationError("Template geometry is not an object")
    try:
        _validate_layout(layout)
    except (TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
        raise GeometryValidationError(f"Malformed layout: {exc}") from exc
    artifact = GeometryArtifact(_source=content, layout=_freeze(layout))
    if template_id != artifact.template_id or REVISIONS.get(template_id) != (
        artifact.revision,
        layout["geometryDigest"],
    ):
        raise GeometryValidationError("Unreviewed template, revision or digest")
    if artifact.revision != expected_revision:
        raise GeometryValidationError(
            f"Geometry revision mismatch: expected {expected_revision}, got {artifact.revision}"
        )
    return artifact


def validate_geometry_file(
    source: str | Path = DEFAULT_GEOMETRY_PATH,
) -> dict[str, Any]:
    """Validate every layout and return machine-readable metrics."""

    path = Path(source)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("layouts"), dict):
        raise GeometryValidationError("Geometry artifact has no layouts")
    metrics: dict[str, Any] = {
        "schemaVersion": data.get("schemaVersion"),
        "layouts": {},
    }
    if set(data["layouts"]) != set(REVISIONS):
        raise GeometryValidationError("Unexpected template set")
    for template_id in data["layouts"]:
        artifact = load_geometry(template_id, path, REVISIONS[template_id][0])
        fields = artifact.layout["fields"]
        metrics["layouts"][template_id] = {
            "revision": artifact.revision,
            "pageCount": artifact.layout["page"]["pageCount"],
            "fieldCount": len(fields),
            "optionCount": sum(len(field["options"]) for field in fields),
            "answerRegionCount": len(artifact.layout.get("answerRegions", [])),
            "status": artifact.layout["status"],
            "physicalCalibration": artifact.layout["provenance"]["physicalCalibration"],
        }
    return metrics


def _validate_layout(layout: Mapping[str, Any]) -> None:
    required = (
        "templateId",
        "layoutId",
        "layoutVersion",
        "status",
        "artworkRevision",
        "geometryDigest",
        "page",
        "fields",
        "regions",
        "answerRegions",
    )
    missing = [key for key in required if key not in layout]
    if missing:
        raise GeometryValidationError(f"Geometry is missing {', '.join(missing)}")
    if (
        layout["status"] != "digitally-measured"
        or layout.get("releaseStatus") != "development-only"
        or layout["calibrationProfileReference"] is not None
        or layout["provenance"]["physicalCalibration"] != "NOT_PERFORMED"
    ):
        raise GeometryValidationError(
            "OSM geometry must remain a non-production development revision"
        )
    page = layout["page"]
    size = page.get("canonicalSizePx")
    if (
        page.get("pageCount", 0) not in (26, 34)
        or not isinstance(size, list)
        or len(size) != 2
    ):
        raise GeometryValidationError("Invalid canonical page dimensions or page count")
    if any(type(value) is not int or value <= 0 for value in size):
        raise GeometryValidationError(
            "Canonical page dimensions must be positive integers"
        )
    if (
        size != [2480, 3508]
        or page["physicalSizeMm"] != [210, 297]
        or page["canonicalDpi"] != 300
        or page["physicalSizePt"] != [595.2756, 841.8898]
        or layout["registrationRevision"] != "pecta-a4-cross@1"
    ):
        raise GeometryValidationError("Wrong frame or registration revision")
    _verify_digest(layout)
    crosses = layout["regions"][0]["crosses"]
    for side in ("odd", "even"):
        if len(crosses[side]) != 4 or len(set(map(tuple, crosses[side]))) != 4:
            raise GeometryValidationError("Four distinct crosses required on each side")
    roles = page.get("pageRoles")
    if not isinstance(roles, dict) or len(roles) != page["pageCount"]:
        raise GeometryValidationError("Every physical page must have exactly one role")
    fields = layout["fields"]
    if not isinstance(fields, list) or not fields:
        raise GeometryValidationError("Geometry has no fields")
    ids = set()
    regions = {}
    slots = set()
    for raw in fields:
        owner = (raw["page"], raw["kind"], raw["slot"])
        if owner in slots:
            raise GeometryValidationError("Duplicate logical field owner")
        slots.add(owner)
        _validate_field(raw, page, roles, ids, regions)
    answers = layout["answerRegions"]
    _validate_answer_regions(answers, page, roles)
    if len({r["regionId"] for r in answers}) != len(answers) or any(
        r["kind"] == "writing" and r["tagFieldId"] not in ids for r in answers
    ):
        raise GeometryValidationError("Invalid or duplicate answer ownership")
    for kind, count in (
        ("romanTag", 21 if page["pageCount"] == 34 else 18),
        ("longNumber", 8 if page["pageCount"] == 34 else 3),
        ("longPart", 8 if page["pageCount"] == 34 else 0),
        ("rollDigit", 6),
        ("paperCodeDigit", 8),
        ("examinerDigit", 6),
    ):
        if sum(f["kind"] == kind for f in fields) != count:
            raise GeometryValidationError(f"Incomplete {kind} fields")
    expected = layout.get("validationEvidence", {})
    mcq = [f for f in fields if f.get("kind") == "mcq"]
    if len(mcq) != 24 or sum(len(f["options"]) for f in mcq) != 96:
        raise GeometryValidationError(
            "Objective geometry must contain 24 physical positions and 96 options"
        )
    if expected.get("expectedMcqOptions") != 96:
        raise GeometryValidationError("MCQ evidence count is inconsistent")


def _validate_field(raw, page, roles, ids, regions) -> None:
    if not isinstance(raw, dict) or not raw.get("fieldId") or raw["fieldId"] in ids:
        raise GeometryValidationError("Field identifiers must be unique and non-empty")
    ids.add(raw["fieldId"])
    number = raw.get("page")
    if (
        type(number) is not int
        or not 1 <= number <= page["pageCount"]
        or str(number) not in roles
    ):
        raise GeometryValidationError(f"Field {raw['fieldId']} has an invalid page")
    if raw.get("pageRole") != roles[str(number)] or not raw.get("slot"):
        raise GeometryValidationError(
            f"Field {raw['fieldId']} has an invalid page role or slot"
        )
    options = raw.get("options")
    if not isinstance(options, list) or len(options) < 2:
        raise GeometryValidationError(
            f"Field {raw['fieldId']} has no complete option set"
        )
    labels = set()
    for option in options:
        if not isinstance(option, dict) or option.get("label") in labels:
            raise GeometryValidationError(
                f"Field {raw['fieldId']} has duplicate option labels"
            )
        labels.add(option["label"])
        center = option.get("centerPt")
        radius = option.get("radiusPt")
        if (
            not isinstance(center, list)
            or len(center) != 2
            or not all(_finite(v) for v in center)
            or not _finite(radius)
            or radius <= 0
        ):
            raise GeometryValidationError(
                f"Field {raw['fieldId']} has invalid option geometry"
            )
        if not (
            radius * 2 <= center[0] <= page["physicalSizePt"][0] - radius * 2
            and radius * 2 <= center[1] <= page["physicalSizePt"][1] - radius * 2
        ):
            raise GeometryValidationError(
                f"Field {raw['fieldId']} has an out-of-page option"
            )
        mask = option["measurement"]
        ratios = [
            mask[k]
            for k in (
                "inner",
                "ringInner",
                "ringOuter",
                "backgroundInner",
                "backgroundOuter",
            )
        ]
        if (
            not all(map(_finite, ratios))
            or not 0 < ratios[0] < ratios[1] < 1 < ratios[2] < ratios[3] < ratios[4]
            or min(ratios[0], ratios[2] - ratios[1], ratios[4] - ratios[3])
            * radius
            * page["canonicalDpi"]
            / 72
            < 1
            or abs(min(option["widthPt"], option["heightPt"]) / 2 - radius) > 0.0001
            or max(option["widthPt"], option["heightPt"]) > 2.25 * radius
        ):
            raise GeometryValidationError("Incompatible outline or empty mask")
        extent = radius * ratios[-1]
        same_page = regions.setdefault(number, [])
        for (x, y), other_extent, other_id in same_page:
            if hypot(center[0] - x, center[1] - y) < extent + other_extent:
                raise GeometryValidationError(
                    f"Mask overlap: {raw['fieldId']} and {other_id}"
                )
        same_page.append((center, extent, raw["fieldId"]))
    kind = raw["kind"]
    digits = list("0123456789")
    math = page["pageCount"] == 34
    expected = {
        "mcq": list("ABCD"),
        "rollDigit": digits,
        "paperCodeDigit": digits,
        "examinerDigit": digits,
        "session": ["Annual", "SecondAnnual"],
        "examPart": ["1", "2"],
        "shift": ["Morning", "Evening"],
        "romanTag": ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix"][
            : 9 if math else 8
        ],
        "longPart": ["A", "B"],
        "longNumber": list("56789" if math else "567"),
    }.get(kind)
    if not expected or [o["label"] for o in options] != expected:
        raise GeometryValidationError(f"Unknown or incomplete {kind} labels")
    axis = 0 if kind in ("mcq", "longPart", "longNumber", "romanTag") else 1
    if any(
        a["centerPt"][axis] >= b["centerPt"][axis]
        for a, b in itertools.pairwise(options)
    ):
        raise GeometryValidationError(f"Incorrect option ordering in {raw['fieldId']}")


def _validate_answer_regions(regions, page, roles) -> None:
    if not isinstance(regions, list):
        raise GeometryValidationError("Answer regions must be an array")
    for region in regions:
        rect = region.get("rectPt") if isinstance(region, dict) else None
        number = region.get("page") if isinstance(region, dict) else None
        if (
            not isinstance(rect, list)
            or len(rect) != 4
            or not all(_finite(v) for v in rect)
            or type(number) is not int
        ):
            raise GeometryValidationError("Invalid answer region")
        x, y, width, height = rect
        if (
            width <= 0
            or height <= 0
            or x < 0
            or y < 0
            or x + width > page["physicalSizePt"][0]
            or y + height > page["physicalSizePt"][1]
        ):
            raise GeometryValidationError("Answer region is clipped or empty")
        if region.get("pageRole") != roles.get(str(number)):
            raise GeometryValidationError("Answer region page role mismatch")


def _verify_digest(layout: Mapping[str, Any]) -> None:
    expected = layout.get("geometryDigest")
    copy = dict(layout)
    copy["geometryDigest"] = None
    actual = hashlib.sha256(
        json.dumps(copy, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if expected != actual:
        raise GeometryValidationError(
            "Geometry digest does not match the immutable contents"
        )


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and isfinite(value)


def _point_to_px(
    point: Iterable[float], layout: Mapping[str, Any]
) -> tuple[float, float]:
    return point_to_pixels(point, float(layout["page"]["canonicalDpi"]))


def point_to_pixels(point: Iterable[float], dpi: float) -> tuple[float, float]:
    """Convert canonical points to a raster at an explicit DPI."""

    if not _finite(dpi) or dpi <= 0:
        raise GeometryValidationError("Raster DPI must be a finite positive value")
    scale = float(dpi) / 72.0
    x, y = point
    if not all(map(_finite, (x, y))):
        raise GeometryValidationError("Non-finite coordinate")
    return float(x) * scale - 0.5, float(y) * scale - 0.5


def _radius_to_px(radius: float, layout: Mapping[str, Any]) -> float:
    return float(radius) * float(layout["page"]["canonicalDpi"]) / 72.0


def convert_point(
    point, source, target, *, raster_size=None, page_size=(595.2756, 841.8898)
):
    """Convert top-left coordinates through normalized page edges, with pixel-centre indexing."""
    units = {
        "points": page_size,
        "mm": (210, 297),
        "normalized": (1, 1),
        "canonical": tuple(v * 300 / 72 for v in page_size),
        "raster": raster_size,
    }
    pixels = {"canonical", "raster"}
    if (
        source not in units
        or target not in units
        or len(point) != 2
        or not all(map(_finite, point))
        or any(
            not units[u]
            or len(units[u]) != 2
            or any(not _finite(v) or v <= 0 for v in units[u])
            for u in (source, target)
        )
    ):
        raise GeometryValidationError("Invalid conversion units, point or raster size")
    return tuple(
        (v + (0.5 if source in pixels else 0)) / a * b
        - (0.5 if target in pixels else 0)
        for v, a, b in zip(point, units[source], units[target])
    )
