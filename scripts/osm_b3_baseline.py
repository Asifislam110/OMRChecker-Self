"""Replay original runner; bind the fresh output root inside every spawned worker."""
from concurrent.futures import ProcessPoolExecutor
import json
import shutil
from datetime import datetime, timezone

import validate_osm_reliability as runner
from osm_b3_prints import OLD, OUT

runner.OUT = OUT/"baseline"


if __name__ == "__main__":
    lock = runner.verify()
    for name in ("outliers", "references"):
        if not (runner.OUT/name).exists():
            shutil.copytree(OLD/name, runner.OUT/name)
    for split in ("held-out", "adversarial"):
        folder = runner.OUT/split
        folder.mkdir(exist_ok=True)
        jobs = []
        for b in runner.inputs(split):
            art, _, _ = runner.setup(b)
            pages = {f["page"] for f in art.layout["fields"]} if split=="held-out" else {3}
            for n in sorted(pages):
                target = folder/f"{b['bookletSerial']}-{n}.json"
                if not target.exists():
                    jobs.append((split,b,n))
        with ProcessPoolExecutor(max_workers=2) as pool:
            print(list(pool.map(runner.job, jobs)))
        assert runner.summarize(split) and runner.verify() == lock
        checks = {}
        for f in (OLD/"review"/split).iterdir():
            if f.is_file():
                checks[f.name] = f.read_bytes() == (OLD/split/f.name).read_bytes()
                if f.name != "start.json" and (folder/f.name).exists():
                    assert f.read_bytes() == (folder/f.name).read_bytes(), f.name
        (folder/"archive-check.json").write_text(json.dumps(checks, indent=1))
        assert all(checks.values())
        print(split, "archive matches", len(checks), datetime.now(timezone.utc))
