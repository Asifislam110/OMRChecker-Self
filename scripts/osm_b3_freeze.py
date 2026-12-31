"""Hash the actual input set and the executable dependency closure before evaluation."""
from datetime import datetime, timezone
import hashlib
import json
import sys

from osm_b3_prints import ROOT, OUT, OLD, PRINTS, SPLITS, manifest
from freeze_osm_reliability import snapshot, sha, verify
from build_osm_masks import ARCHIVE
from src.reliable_omr.booklet.measurement import BLANKS


def audit(phase, create=False):
    original = verify()
    assert manifest() == json.loads((PRINTS/"issuance.json").read_bytes())
    files = [*PRINTS.glob("*"), *[ARCHIVE/f"TEST_ONLY_{k}_{v[0]}.pdf" for k,v in BLANKS.items()]]
    scripts = ROOT/"OMRChecker-Self/scripts"
    files += [scripts/f"osm_b3_{n}.py" for n in ("freeze","prints","identity")]
    if phase == "final":
        files += [*scripts.glob("osm_b3_*.py"), *[p for p in (OUT/"bank").glob("*") if p.is_file()],
                  OUT/"identity-freeze.json", OUT/"plan.json", ROOT/"OMRChecker-Self/src/tests/test_booklet_b3.py"]
    assert len(list(PRINTS.glob("*.pdf"))) == 40
    record = dict(original=original, base=snapshot(), seeds=SPLITS,
                  files={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(files))})
    dest = OUT/f"{phase}-freeze.json"
    if create:
        with dest.open("x") as stream:
            json.dump(dict(utc=datetime.now(timezone.utc).isoformat(), record=record), stream, indent=1)
    if json.dumps(record, sort_keys=True) != json.dumps(json.loads(dest.read_bytes())["record"], sort_keys=True):
        raise RuntimeError("Freeze mismatch")
    return sha(dest)


if __name__ == "__main__":
    print(audit(sys.argv[1], "--create" in sys.argv))
