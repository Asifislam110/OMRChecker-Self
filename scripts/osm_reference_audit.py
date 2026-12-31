"""Reconstruct ONLY archived TEST_ONLY first prints; check pre-existing 2B digests."""
import hashlib
import json

import cv2
import numpy as np

from build_osm_masks import ARCHIVE, ROOT, verified, issuance
from src.reliable_omr.booklet.measurement import BLANKS, MASK_DIR, _samples, binding, load_geometry
from src.reliable_omr.booklet.reader import BookletPageReader
from src.reliable_omr.imaging import iter_pdf_pages

REPORT = "b4f3a68c4b9d38669573045161f444b550677d6f367bf46072d66ba50f4ee9b3"
DEST = ROOT / "artifacts/osm/phase-2b2/references"


def main():
    cv2.setNumThreads(1)
    DEST.mkdir(exist_ok=True)
    data = verified(ARCHIVE.parent/"validation-report.json", REPORT)
    pages = {(p["serial"], p["page"]): p for p in json.loads(data)["pages"]
             if p["case"] == "clean" and p["dpi"] == 300}
    pins = {}
    reader = BookletPageReader()
    for code, (serial, digest) in BLANKS.items():
        issued = issuance(serial)
        pdf = verified(ARCHIVE/f"TEST_ONLY_{code}_{serial}.pdf", digest)
        art = load_geometry(code, expected_revision=issued["geometryRevision"])
        pack = (MASK_DIR/(code+".mask")).read_bytes()
        pins[code] = dict(binding=binding(art), pages={})
        for n, img in enumerate(iter_pdf_pages(pdf, 300, 34, 60000000), 1):
            if not art.page_fields(n):
                continue
            ref = reader.read_registered_page(img)
            ref.verify(art, issued)
            record = pages[serial, n]
            assert record["pdfSha256"] == digest and ref.canonical_sha256 == record["canonicalHash"]
            samples, _ = _samples(art, art.to_page_template(n), pack)
            for sample in samples.values():
                assert np.array_equal(ref.canonical[sample.window.roi][sample.excluded], sample.blank_excluded)
            assert cv2.imwrite(str(DEST/f"{serial}-{n}.png"), ref.canonical)
            pins[code]["pages"][str(n)] = ref.canonical_sha256
            print(serial, n, len(samples), flush=True)
    raw = json.dumps(pins, sort_keys=True, indent=1).encode()
    (DEST/"pins.json").write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
