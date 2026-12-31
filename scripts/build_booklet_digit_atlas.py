"""Build the printed-digit atlas used to verify booklet page and serial labels.

The atlas is one row of ten equally wide cells, digits 0-9, rasterised from the
label font at the label size and the canonical resolution. It is committed next
to the booklet layout, so reading labels needs no font at run time.

    python scripts/build_booklet_digit_atlas.py --font C:/Windows/Fonts/arial.ttf
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reliable_omr.booklet.layout import load_booklet_layout  # noqa: E402
from src.reliable_omr.opencv import require_cv2  # noqa: E402

FONT_SIZE_PT = 9.0
# Arial digits rise 0.716 em above the baseline and do not descend.
DIGIT_HEIGHT_EM = 0.716
VERTICAL_PADDING_PT = 0.75


def build_atlas(font_path: Path, advance_pt: float, dpi: float) -> np.ndarray:
    import pymupdf

    scale = dpi / 72.0
    height_pt = FONT_SIZE_PT * DIGIT_HEIGHT_EM + 2.0 * VERTICAL_PADDING_PT
    cell_width = int(round(advance_pt * scale))
    cells = []
    for digit in "0123456789":
        # One digit per page keeps the same sub-pixel phase for every cell.
        document = pymupdf.open()
        page = document.new_page(width=advance_pt, height=height_pt)
        page.insert_text(
            (0, height_pt - VERTICAL_PADDING_PT),
            digit,
            fontname="label",
            fontfile=str(font_path),
            fontsize=FONT_SIZE_PT,
        )
        pixmap = page.get_pixmap(
            matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csGRAY, alpha=False
        )
        cell = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
            pixmap.height, pixmap.width
        )
        document.close()
        padded = np.full((cell.shape[0], cell_width), 255, dtype=np.uint8)
        padded[:, : min(cell_width, cell.shape[1])] = cell[:, :cell_width]
        cells.append(padded)
    return np.hstack(cells)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--font", type=Path, required=True, help="Label font file (Arial Regular)")
    parser.add_argument("--layout", type=Path, default=None, help="Booklet layout JSON")
    args = parser.parse_args()
    if not args.font.is_file():
        parser.error("Font file not found: {}".format(args.font))
    layout = load_booklet_layout(args.layout)
    atlas = build_atlas(args.font, layout.label_reader.advance_pt, layout.dpi)
    encoded, buffer = require_cv2().imencode(".png", atlas)
    if not encoded:
        raise RuntimeError("Could not encode the digit atlas")
    layout.label_reader.atlas_path.write_bytes(buffer.tobytes())
    print(
        "Wrote {} ({}x{} px, {} px per digit)".format(
            layout.label_reader.atlas_path, atlas.shape[1], atlas.shape[0], atlas.shape[1] // 10
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
