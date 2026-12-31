"""Generate new TEST_ONLY issuances with the unchanged Angular E-Sheet renderer."""
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "artifacts/osm/phase-2b2"
OUT = OLD.with_name("phase-2b3")
PRINTS = OUT / "prints"
SPLITS = {"development": 67453, "calibration": 89371, "held-out": 163849, "adversarial": 292531}
SERIALS = """000941101 000942101 000943101 000944101 000000001 000000011
111111111 888888888 999999999 101010101 181818181 123456789 987654321
777777777 666666666 555555555 444444444 333333333 222222222 011110110""".split()


def manifest():
    original = json.loads((OLD/"prints/issuance.json").read_bytes())
    items = []
    for i, serial in enumerate(SERIALS):
        for j, base in enumerate(original["booklets"][:2]):
            number = serial if not j else (serial[:6]+"201" if i < 4 else f"{int(serial)+13:09}"[-9:])
            items.append(json.loads(json.dumps(base).replace(base["bookletSerial"], number)))
    assert len({b["bookletSerial"] for b in items}) == 40
    return dict(original, purpose="TEST_ONLY 2B.3 isolated controls", booklets=items)


def pdf_path(b):
    return PRINTS / f"TEST_ONLY_{b['templateCode']}_{b['bookletSerial']}.pdf"


if __name__ == "__main__":
    PRINTS.mkdir()
    issue = PRINTS/"issuance.json"
    issue.write_text(json.dumps(manifest(), indent=2))
    subprocess.run(["node", "KeapLearnNew/scripts/osm/generate-test-booklets.mjs",
                    "--out", PRINTS, "--manifest", issue, "--geometry",
                    "docs/osm/geometry/OSM_GEOMETRY_v2.json"], cwd=ROOT, check=True)
