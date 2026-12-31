"""Map a scanned page onto the canonical frame using its four crosses."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.reliable_omr.booklet.layout import BookletLayout
from src.reliable_omr.opencv import require_cv2


@dataclass(frozen=True)
class Registration:
    # Clockwise rotation of the page content as it appears in the source image.
    rotation_degrees: int
    # 3x3 projective transform from source pixels to canonical pixels.
    transform: np.ndarray

    def to_canonical(self, points: np.ndarray) -> np.ndarray:
        """Map an ``(n, 2)`` array of source points into the canonical frame."""

        homogeneous = np.hstack([points, np.ones((len(points), 1))]) @ self.transform.T
        return homogeneous[:, :2] / homogeneous[:, 2:3]


def quad_metrics(centres: np.ndarray) -> Dict[str, float]:
    """Shape of the cross quadrilateral, given corners clockwise from top left."""

    top_left, top_right, bottom_right, bottom_left = centres
    top = float(np.linalg.norm(top_right - top_left))
    bottom = float(np.linalg.norm(bottom_right - bottom_left))
    left = float(np.linalg.norm(bottom_left - top_left))
    right = float(np.linalg.norm(bottom_right - top_right))
    angles = []
    for index in range(4):
        before = centres[index - 1] - centres[index]
        after = centres[(index + 1) % 4] - centres[index]
        cosine = float(
            np.dot(before, after) / (np.linalg.norm(before) * np.linalg.norm(after))
        )
        angles.append(float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))))
    horizontal, vertical = (top + bottom) / 2.0, (left + right) / 2.0
    return {
        "horizontal_px": horizontal,
        "vertical_px": vertical,
        "horizontal_side_ratio": top / bottom,
        "vertical_side_ratio": left / right,
        "aspect": max(horizontal, vertical) / min(horizontal, vertical),
        "max_corner_error_degrees": max(abs(angle - 90.0) for angle in angles),
    }


def quad_problem(metrics: Dict[str, float], layout: BookletLayout) -> Optional[str]:
    """Why these crosses cannot be the corners of one flat page, if they cannot."""

    tolerances = layout.tolerances
    for name in ("horizontal_side_ratio", "vertical_side_ratio"):
        if abs(metrics[name] - 1.0) > tolerances["quad_side_ratio"]:
            return "Opposite sides of the cross frame differ ({} {:.3f})".format(
                name, metrics[name]
            )
    if (
        abs(metrics["aspect"] / layout.cross_aspect - 1.0)
        > tolerances["quad_aspect_ratio"]
    ):
        return "The cross frame has the wrong proportions ({:.3f}, expected {:.3f})".format(
            metrics["aspect"], layout.cross_aspect
        )
    if metrics["max_corner_error_degrees"] > tolerances["quad_corner_degrees"]:
        return "The cross frame is not rectangular ({:.1f} degrees off)".format(
            metrics["max_corner_error_degrees"]
        )
    return None


def candidate_registrations(
    centres: np.ndarray, metrics: Dict[str, float], layout: BookletLayout
) -> List[Registration]:
    """The two rotations the crosses allow.

    The crosses form a symmetric rectangle, so they cannot tell a page from the
    same page turned upside down. The caller decides using the header codes.
    """

    cv2 = require_cv2()
    portrait = metrics["vertical_px"] > metrics["horizontal_px"]
    target = layout.cross_centres_px("odd").astype(np.float32)
    candidates = []
    for quarter_turns in (0, 2) if portrait else (1, 3):
        # After k clockwise quarter turns the page's top-left cross is seen
        # k corners further round the image.
        source = np.roll(centres, -quarter_turns, axis=0).astype(np.float32)
        candidates.append(
            Registration(
                rotation_degrees=quarter_turns * 90,
                transform=cv2.getPerspectiveTransform(source, target).astype(np.float64),
            )
        )
    return candidates


def rectify(
    gray: np.ndarray,
    registration: Registration,
    layout: BookletLayout,
    height_px: Optional[int] = None,
) -> np.ndarray:
    """Resample the page, or only its top ``height_px`` rows, into the canonical frame."""

    cv2 = require_cv2()
    width, height = layout.canonical_size_px
    return cv2.warpPerspective(
        gray,
        registration.transform,
        (width, height if height_px is None else min(height, height_px)),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )


def side_hint(
    source_size: Tuple[int, int], registration: Registration, layout: BookletLayout
) -> Optional[str]:
    """Which side the artwork position suggests, when the scan kept its margins.

    Even pages carry their artwork further left on the sheet. This is evidence
    only: a cropped scan gives no hint, and the page codes decide the side.
    """

    width, height = source_size
    centre = registration.to_canonical(np.asarray([[width / 2.0, height / 2.0]]))[0]
    offset_pt = centre[0] / layout.px_per_pt - layout.width_pt / 2.0
    tolerance = layout.tolerances["side_hint_pt"]
    if abs(offset_pt) <= tolerance:
        return "odd"
    if abs(offset_pt - layout.even_side_shift_pt) <= tolerance:
        return "even"
    return None
