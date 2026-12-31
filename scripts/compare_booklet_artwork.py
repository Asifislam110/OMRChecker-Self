"""Compare printed booklet artwork with a reference PDF, page by page.

Both pages are registered by their crosses, so the comparison is of artwork
position relative to the crosses, which is what recognition depends on. The
identity header is excluded: its codes are meant to differ.

    python scripts/compare_booklet_artwork.py --reference ref.pdf --generated out.pdf --csv result.csv

For each page it reports how much of the reference ink the generated page
reproduces within the tolerance, and how much generated ink the reference has.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reliable_omr.booklet.crosses import detect_crosses  # noqa: E402
from src.reliable_omr.booklet.layout import load_booklet_layout  # noqa: E402
from src.reliable_omr.booklet.registration import (  # noqa: E402
    candidate_registrations,
    quad_metrics,
    rectify,
)
from src.reliable_omr.imaging import decode_pages  # noqa: E402
from src.reliable_omr.opencv import require_cv2  # noqa: E402

INK_THRESHOLD = 128  # darker than this is ink; the grey SAMPLE watermark is not
TOLERANCE_PT = 0.75
MATCH_FRACTION = 0.98


def registered_ink(page: np.ndarray, layout) -> np.ndarray:
    """Ink mask of an upright page in the canonical frame, header excluded."""

    detection = detect_crosses(page, layout)
    if not detection.complete:
        raise ValueError("crosses not found: {}".format(detection.rejected))
    centres = detection.centres()
    upright = candidate_registrations(centres, quad_metrics(centres), layout)[0]
    ink = rectify(page, upright, layout) < INK_THRESHOLD
    ink[: layout.header_height_px()] = False
    return ink


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()

    cv2 = require_cv2()
    layout = load_booklet_layout()
    _, reference = decode_pages(args.reference.read_bytes(), layout.dpi, 99)
    _, generated = decode_pages(args.generated.read_bytes(), layout.dpi, 99)
    if len(reference) != len(generated):
        raise SystemExit("Page counts differ: {} and {}".format(len(reference), len(generated)))
    reach = int(round(TOLERANCE_PT * layout.px_per_pt))
    kernel = np.ones((2 * reach + 1, 2 * reach + 1), dtype=np.uint8)

    rows = []
    for number, (ref_page, gen_page) in enumerate(zip(reference, generated), start=1):
        ref, gen = registered_ink(ref_page, layout), registered_ink(gen_page, layout)
        near_gen = cv2.dilate(gen.astype(np.uint8), kernel).astype(bool)
        near_ref = cv2.dilate(ref.astype(np.uint8), kernel).astype(bool)
        reproduced = float((ref & near_gen).sum()) / max(1, int(ref.sum()))
        expected = float((gen & near_ref).sum()) / max(1, int(gen.sum()))
        rows.append({
            "page": number,
            "reference_ink_px": int(ref.sum()),
            "generated_ink_px": int(gen.sum()),
            "reference_ink_reproduced": round(reproduced, 4),
            "generated_ink_in_reference": round(expected, 4),
            "matches": reproduced >= MATCH_FRACTION and expected >= MATCH_FRACTION,
        })
    with args.csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    matching = [row["page"] for row in rows if row["matches"]]
    print("{}: {}/{} pages match within {} pt".format(args.generated.name, len(matching), len(rows), TOLERANCE_PT))
    for row in rows:
        if not row["matches"]:
            print("  page {page:02d}: reference ink reproduced {reference_ink_reproduced:.3f}, "
                  "generated ink in reference {generated_ink_in_reference:.3f}".format(**row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
