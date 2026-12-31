"""Locate the four plus-cross registration marks near the corners of a page."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.reliable_omr.booklet.layout import CORNERS, BookletLayout
from src.reliable_omr.opencv import require_cv2


@dataclass(frozen=True)
class CrossMark:
    corner: str
    # Sub-pixel centre in source image pixels.
    centre: Tuple[float, float]
    score: float
    runner_up: float
    scale: float


@dataclass(frozen=True)
class CrossDetection:
    marks: Dict[str, CrossMark]
    # Corners with no confident, unique cross, and why.
    rejected: Dict[str, str]

    @property
    def complete(self) -> bool:
        return len(self.marks) == len(CORNERS)

    def centres(self) -> np.ndarray:
        """Centres in ``CORNERS`` order; only valid when complete."""

        return np.asarray(
            [self.marks[corner].centre for corner in CORNERS], dtype=np.float64
        )


def cross_template(layout: BookletLayout, px_per_pt: float) -> np.ndarray:
    """Antialiased picture of one cross on white, as printed at this scale."""

    cv2 = require_cv2()
    oversample = 4
    margin = layout.cross_detection.template_margin_pt
    side_pt = layout.arm_length_pt + 2.0 * margin
    side = max(9, int(round(side_pt * px_per_pt)))
    unit = side * oversample / side_pt
    canvas = np.full((side * oversample, side * oversample), 255, dtype=np.uint8)

    def fill(x0: float, y0: float, x1: float, y1: float) -> None:
        canvas[
            int(round(y0 * unit)) : int(round(y1 * unit)),
            int(round(x0 * unit)) : int(round(x1 * unit)),
        ] = 0

    centre = side_pt / 2.0
    arm, stroke, square = (
        layout.arm_length_pt / 2.0,
        layout.stroke_pt / 2.0,
        layout.centre_square_pt / 2.0,
    )
    fill(centre - arm, centre - stroke, centre + arm, centre + stroke)
    fill(centre - stroke, centre - arm, centre + stroke, centre + arm)
    fill(centre - square, centre - square, centre + square, centre + square)
    return cv2.resize(canvas, (side, side), interpolation=cv2.INTER_AREA)


def detect_crosses(gray: np.ndarray, layout: BookletLayout) -> CrossDetection:
    """Find one cross in each corner window of a page in any 90-degree rotation."""

    height, width = gray.shape[:2]
    settings = layout.cross_detection
    # Only an estimate: a cropped or padded scan is covered by the scale sweep.
    px_per_pt = max(height, width) / layout.height_pt
    window = int(round(settings.search_window_pt * px_per_pt))
    window = min(window, height // 2, width // 2)
    origins = {
        "top_left": (0, 0),
        "top_right": (width - window, 0),
        "bottom_right": (width - window, height - window),
        "bottom_left": (0, height - window),
    }
    templates = [
        (scale, cross_template(layout, px_per_pt * scale)) for scale in settings.scales
    ]
    marks: Dict[str, CrossMark] = {}
    rejected: Dict[str, str] = {}
    for corner in CORNERS:
        x0, y0 = origins[corner]
        patch = gray[y0 : y0 + window, x0 : x0 + window]
        found = _best_match(patch, templates, layout.arm_length_pt * px_per_pt)
        if found is None:
            rejected[corner] = "The corner area is too small to search"
            continue
        (cx, cy), score, runner_up, scale = found
        if score < settings.min_score:
            rejected[corner] = "No cross found (best match {:.2f})".format(score)
        elif score - runner_up < settings.min_margin:
            rejected[corner] = "More than one cross-like mark ({:.2f} and {:.2f})".format(
                score, runner_up
            )
        else:
            marks[corner] = CrossMark(
                corner=corner,
                centre=(x0 + cx, y0 + cy),
                score=score,
                runner_up=runner_up,
                scale=scale,
            )
    return CrossDetection(marks=marks, rejected=rejected)


def _best_match(
    patch: np.ndarray, templates: List[Tuple[float, np.ndarray]], exclusion_px: float
) -> Optional[Tuple[Tuple[float, float], float, float, float]]:
    cv2 = require_cv2()
    best = None
    for scale, template in templates:
        if min(patch.shape[:2]) <= template.shape[0]:
            continue
        response = np.nan_to_num(
            cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        _, score, _, (px, py) = cv2.minMaxLoc(response)
        if best is not None and score <= best[1]:
            continue
        # The strongest response away from the peak shows whether it is unique.
        others = response.copy()
        radius = int(np.ceil(exclusion_px))
        others[
            max(0, py - radius) : py + radius + 1, max(0, px - radius) : px + radius + 1
        ] = -1.0
        runner_up = max(0.0, float(others.max()))
        half = (template.shape[0] - 1) / 2.0
        centre = (
            px + half + _peak_offset(response[py, :], px),
            py + half + _peak_offset(response[:, px], py),
        )
        best = (centre, float(score), runner_up, scale)
    return best


def _peak_offset(values: np.ndarray, index: int) -> float:
    """Sub-pixel position of a peak from a parabola through its neighbours."""

    if index <= 0 or index >= len(values) - 1:
        return 0.0
    left, mid, right = (float(values[index + step]) for step in (-1, 0, 1))
    curvature = left - 2.0 * mid + right
    if curvature >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (left - right) / curvature, -0.5, 0.5))
