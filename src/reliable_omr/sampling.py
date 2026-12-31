"""Opt-in normalized sampling windows. No workflow, labels or decision rules."""

from dataclasses import dataclass
from math import ceil, floor, isfinite

import numpy as np


@dataclass(frozen=True)
class Window:
    roi: tuple[slice, slice]
    distance: np.ndarray
    interior: np.ndarray
    ring: np.ndarray
    background: np.ndarray
    footprint: np.ndarray


def normalized_window(size, center, radii, ratios):
    """Pixel centres, not rounded ellipse drawing primitives."""
    if not all(isfinite(x) for x in (*center, *radii, *ratios)):
        raise ValueError("invalid_measurement_geometry")
    inner, start, end, near, outer = ratios
    if not (0 < inner < start < 1 < end < near < outer
            and min(radii) > 0 and max(radii) * outer <= 256):
        raise ValueError("invalid_measurement_geometry")
    bounds = []
    for limit, c, r in zip(size, center, radii, strict=True):
        extent = ceil(r * outer) + 1
        lo, hi = floor(c) - extent, floor(c) + extent + 1
        if lo < 0 or hi > limit:
            raise ValueError("bubble_roi_clipped")
        bounds.append(slice(lo, hi))
    x, y = bounds
    yy, xx = np.ogrid[y, x]
    d = np.hypot((xx - center[0]) / radii[0], (yy - center[1]) / radii[1])
    return Window((y, x), d, d <= inner, (d >= start) & (d <= end),
                  (d >= near) & (d <= outer), d <= outer)


@dataclass(frozen=True)
class Sample:
    window: Window
    excluded: np.ndarray
    blank_excluded: np.ndarray

    @property
    def inner(self):
        return self.window.interior & ~self.excluded

    def evidence(self, gray):
        w = self.window
        crop = gray[w.roi]
        if crop.shape != w.interior.shape:
            raise ValueError("bubble_roi_clipped")
        kept = int(self.inner.sum())
        total = int(w.interior.sum())
        background = crop[w.background]
        # Additional darkening inside a protected label is evidence, not a
        # reason to expand the exclusion or to assume a blank.
        delta = self.blank_excluded.astype(np.int16) - crop[self.excluded]
        return dict(innerPx=total, usablePx=kept,
                    usablePct=round(100 * kept / max(total, 1), 4),
                    backgroundPx=int(background.size),
                    backgroundMedian=float(np.median(background)) if background.size else 0,
                    ringDarkPx=int((crop[w.ring] < 180).sum()),
                    backgroundInkPx=int((background < 128).sum()),
                    innerInkPx=int((crop[self.inner] < 128).sum()),
                    protectedDarkenedPx=int((delta >= 32).sum()),
                    protectedDelta=int(np.maximum(delta, 0).sum()))

