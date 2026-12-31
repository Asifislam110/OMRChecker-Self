"""Read the short printed digit labels under the header codes.

This is a narrow reader for one known font at one known size on a registered
page. It matches each digit position against a ten-glyph atlas and abstains
unless every position is a clear match. It is not handwriting recognition.
"""

from pathlib import Path
from typing import List

import numpy as np

from src.reliable_omr.booklet.contracts import LabelRead
from src.reliable_omr.booklet.layout import BookletLayout, BookletLayoutError, Region
from src.reliable_omr.opencv import require_cv2


DIGITS = "0123456789"


class DigitAtlas:
    """Ten equally wide glyph images, digits 0-9, at the canonical resolution."""

    def __init__(self, glyphs: List[np.ndarray]):
        if len(glyphs) != len(DIGITS):
            raise BookletLayoutError("A digit atlas needs exactly ten glyphs")
        self.glyphs = glyphs

    @classmethod
    def load(cls, path: Path) -> "DigitAtlas":
        cv2 = require_cv2()
        try:
            encoded = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        except OSError as exc:
            raise BookletLayoutError(
                "Could not read digit atlas '{}': {}".format(path, exc)
            ) from exc
        strip = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
        if strip is None or strip.shape[1] % len(DIGITS) != 0:
            raise BookletLayoutError("Digit atlas '{}' is not valid".format(path))
        width = strip.shape[1] // len(DIGITS)
        return cls([strip[:, i * width : (i + 1) * width] for i in range(len(DIGITS))])


def read_label(
    canonical: np.ndarray,
    region: Region,
    digit_count: int,
    atlas: DigitAtlas,
    layout: BookletLayout,
) -> LabelRead:
    """Read ``digit_count`` evenly spaced digits from a label area."""

    cv2 = require_cv2()
    unread = LabelRead(
        role=region.role,
        read=False,
        text=None,
        expected_digits=digit_count,
        glyph_scores=[],
        glyph_margins=[],
        region_px=region.as_list(),
    )
    crop = canonical[region.y : region.y + region.height, region.x : region.x + region.width]
    glyph_height, glyph_width = atlas.glyphs[0].shape
    advance = layout.label_reader.advance_pt * layout.px_per_pt
    offsets = [int(round(index * advance)) for index in range(digit_count)]
    positions_x = crop.shape[1] - glyph_width + 1 - offsets[-1]
    if positions_x <= 0 or crop.shape[0] < glyph_height:
        return unread

    # One response map per digit; the 3x3 maximum lets each glyph sit a pixel
    # off the ideal grid, which rounding of the advance makes unavoidable.
    jitter = np.ones((3, 3), dtype=np.uint8)
    responses = np.stack(
        [
            cv2.dilate(
                np.clip(
                    np.nan_to_num(
                        cv2.matchTemplate(crop, glyph, cv2.TM_CCOEFF_NORMED),
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    ),
                    -1.0,
                    1.0,
                ),
                jitter,
            )
            for glyph in atlas.glyphs
        ]
    )
    strongest = responses.max(axis=0)
    total = sum(strongest[:, offset : offset + positions_x] for offset in offsets)
    row, column = np.unravel_index(int(np.argmax(total)), total.shape)

    text, scores, margins = "", [], []
    for offset in offsets:
        ranked = np.sort(responses[:, row, column + offset])
        text += DIGITS[int(np.argmax(responses[:, row, column + offset]))]
        scores.append(round(float(ranked[-1]), 4))
        margins.append(round(float(ranked[-1] - ranked[-2]), 4))
    settings = layout.label_reader
    clear = min(scores) >= settings.min_score and min(margins) >= settings.min_margin
    return LabelRead(
        role=region.role,
        read=clear,
        text=text if clear else None,
        expected_digits=digit_count,
        glyph_scores=scores,
        glyph_margins=margins,
        region_px=region.as_list(),
    )
