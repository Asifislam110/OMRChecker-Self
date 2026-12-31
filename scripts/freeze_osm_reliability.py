"""Create once per evaluation directory. A changed implementation needs fresh holdout."""
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from osm_reliability_fixtures import OUT, PRINTS, SPLITS, VERSION, ROOT
from src.reliable_omr.booklet.measurement import GEOMETRY_SHA, PACKS, PROFILE


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def snapshot():
    repo = Path(__file__).resolve().parents[1]
    lib = repo/"src/reliable_omr"
    scripts = repo/"scripts"
    files = [*lib.rglob("*.py"), *(lib/"booklet/layouts").rglob("*.json"),
             *(lib/"booklet/layouts").rglob("*.mask"), *(lib/"booklet/layouts").rglob("*.png"),
             *scripts.glob("*reliability*.py"), scripts/"osm_reference_audit.py",
             scripts/"build_osm_masks.py", scripts/"investigate_osm_glare.py",
             scripts/"validate_osm_measurement.py", scripts/"run_osm_geometry.py",
             repo/"src/tests/test_booklet_reliability.py",
             ROOT/"KeapLearnNew/scripts/osm/generate-test-booklets.mjs",
             *PRINTS.glob("*.pdf"), *PRINTS.glob("*.json"), *OUT.glob("references/*"),
             OUT/"calibration.json", OUT/"outliers/regression.json"]
    return dict(generator=VERSION, splits=SPLITS, maskRevision=PROFILE, masks=PACKS,
                geometry=GEOMETRY_SHA, python=platform.python_version(), numpy=np.__version__,
                opencv=cv2.__version__, pymupdf=pymupdf.VersionBind,
                files={f.relative_to(ROOT).as_posix(): sha(f) for f in sorted(files)})


def verify():
    record = json.loads((OUT/"freeze.json").read_bytes())
    if json.dumps(record["snapshot"], sort_keys=True) != json.dumps(snapshot(), sort_keys=True):
        raise RuntimeError("Freeze mismatch; do not evaluate this holdout")
    return sha(OUT/"freeze.json")


if __name__ == "__main__":
    assert not (OUT/"held-out").exists()
    data = snapshot()
    with (OUT/"freeze.json").open("x") as stream:
        json.dump(dict(utc=datetime.now(timezone.utc).isoformat(), snapshot=data), stream, indent=1)
    print(verify())
