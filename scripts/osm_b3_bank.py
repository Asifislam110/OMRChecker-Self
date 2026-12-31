"""Independent first-print calibration only; never consume challenge images or mark patterns."""
import json
import cv2
import numpy as np
import pymupdf

from build_osm_masks import ARCHIVE, verified
from osm_b3_prints import OUT, OLD
from osm_reliability_fixtures import raster
from src.reliable_omr.booklet.measurement import BLANKS
from src.reliable_omr.booklet.reader import BookletPageReader
from src.reliable_omr.booklet.registered import fingerprint

BANK = OUT/"bank"
MODES = ("native", "jpeg95", "jpeg85", "jpeg70", "jpeg50", "dpi150", "dpi200", "dpi600")


def compile_bank():
    BANK.mkdir()
    records = {}
    for code, (serial, sha) in BLANKS.items():
        data = verified(ARCHIVE/f"TEST_ONLY_{code}_{serial}.pdf", sha)
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            for mode in MODES:
                img = raster(doc, 3, int(mode[3:]) if mode.startswith("dpi") else 300)
                if mode.startswith("jpeg"):
                    img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY,int(mode[4:])])[1], 0)
                frame = BookletPageReader().read_registered_page(img)
                key = f"{serial}-{mode}"
                assert frame.canonical is not None and frame.read.registration.method=="four_cross_homography"
                if mode=="native":
                    assert frame.canonical_sha256 == fingerprint(cv2.imread(str(OLD/f"references/{serial}-3.png"),0))
                records[key] = dict(pdf=sha, source=frame.source_sha256, canonical=frame.canonical_sha256,
                                    transform=frame.read.registration.transform, mode=mode, template=code)
                assert cv2.imwrite(str(BANK/(key+".png")), frame.canonical)
                print(key, frame.canonical_sha256, flush=True)
    (BANK/"pins.json").write_text(json.dumps(records, sort_keys=True, indent=1))


if __name__ == "__main__":
    compile_bank()
