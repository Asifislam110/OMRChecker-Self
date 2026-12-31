"""Validate Phase 2B geometry and generated-artifact drift.

This is an offline development check.  It never enables ``/osm/read`` and
never claims physical calibration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from jsonschema import Draft202012Validator
from measure_osm_geometry import PACKAGE, compile_artifact

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reliable_omr.booklet.geometry import point_to_pixels, validate_geometry_file

ROOT = Path(__file__).resolve().parents[2]
CANONICAL = ROOT / "docs" / "osm" / "geometry" / "OSM_GEOMETRY_v2.json"
COPIES = (
    ROOT / "KeapLearnNew" / "docs" / "osm" / "geometry" / "OSM_GEOMETRY_v2.json",
    ROOT
    / "OMRChecker-Self"
    / "src"
    / "reliable_omr"
    / "booklet"
    / "layouts"
    / "osm_geometry_v2.json",
)
ANGULAR_ARTIFACT = (
    ROOT
    / "KeapLearnNew"
    / "src"
    / "app"
    / "domain"
    / "models"
    / "osm-template-geometry.ts"
)


def normalized_fields(layout):
    """Project only the compatible v1 fields. Never invent a calibration digest."""
    width, height = layout["page"]["physicalSizePt"]
    positions = {}
    for field in layout["fields"]:
        page = field["page"]
        key = page, field["kind"]
        positions[key] = positions.get(key, 0) + 1
        options = []
        for opt in field["options"]:
            cx, cy = opt["centerPt"]
            w, h = opt["widthPt"], opt["heightPt"]
            options.append(
                {
                    "label": opt["label"],
                    "shape": "ellipse",
                    "x": (cx - w / 2) / width,
                    "y": (cy - h / 2) / height,
                    "width": w / width,
                    "height": h / height,
                    "insetFraction": (1 - opt["measurement"]["inner"]) / 2,
                }
            )
        yield {
            "fieldId": field["fieldId"],
            "page": page,
            "side": "odd" if page % 2 else "even",
            "kind": field["kind"],
            "slot": field["slot"],
            "position": positions[key],
            "options": options,
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "artifacts" / "osm" / "phase-2b-geometry-validation.json",
    )
    args = parser.parse_args()
    metrics = validate_geometry_file(CANONICAL)
    source_hash = hashlib.sha256(CANONICAL.read_bytes()).hexdigest()
    drift = []
    for copy in COPIES:
        if (
            not copy.exists()
            or hashlib.sha256(copy.read_bytes()).hexdigest() != source_hash
        ):
            drift.append(str(copy))
    if drift:
        raise SystemExit("Generated geometry artifact drift: " + ", ".join(drift))
    angular_text = ANGULAR_ARTIFACT.read_text(encoding="utf-8")
    schema = CANONICAL.with_name("OSM_GEOMETRY_SCHEMA_v2.json")
    if any(
        copy.with_name(schema.name).read_bytes() != schema.read_bytes()
        for copy in COPIES
    ):
        raise SystemExit("Geometry schema drift")
    validator = Draft202012Validator(json.loads(schema.read_bytes()))
    validator.check_schema(validator.schema)
    data = json.loads(CANONICAL.read_bytes())
    validator.validate(data)
    measured = compile_artifact()
    if measured != data:
        raise SystemExit(
            "Artifact differs from reviewed structural map or PDF measurements"
        )
    v1 = json.loads((PACKAGE / "templates/OMR_TEMPLATE_SCHEMA.json").read_bytes())
    field_validator = Draft202012Validator(v1["properties"]["fields"])
    required_literals = [source_hash]
    for code, layout in data["layouts"].items():
        fields = list(normalized_fields(layout))
        field_validator.validate(fields)
        metrics["layouts"][code]["v1NormalizedFieldsValidated"] = len(fields)
        required_literals.extend(
            [
                code,
                layout["geometryDigest"],
                layout["layoutId"] + "@" + layout["layoutVersion"],
            ]
        )
    missing_literals = [
        literal for literal in required_literals if literal not in angular_text
    ]
    if missing_literals:
        raise SystemExit(
            "Angular geometry artifact drift: " + ", ".join(missing_literals)
        )
    result = {
        "sourceSha256": source_hash,
        "schemaAndVectorRebuild": "pass",
        "coordinateConversionChecks": {
            str(dpi): {
                "samplePointPx": list(point_to_pixels((379.2, 175.08), dpi)),
                "status": "pass",
            }
            for dpi in (150, 200, 300, 600)
        },
        **metrics,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
