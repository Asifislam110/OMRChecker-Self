"""Read QR and Code 128 symbols with ZXing-C++."""

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np

from src.reliable_omr.booklet.layout import Region
from src.reliable_omr.opencv import require_cv2


class CodeReaderUnavailableError(RuntimeError):
    """Raised when the ZXing-C++ binding is not installed."""


@dataclass(frozen=True)
class DecodedSymbol:
    # Exactly as decoded: no trimming, padding or numeric conversion.
    text: str
    raw_hex: str
    symbology: str
    # Centre of the symbol in the coordinates of the image that was read.
    centre: Tuple[float, float]


def _zxing():
    try:
        import zxingcpp
    except ImportError as exc:
        raise CodeReaderUnavailableError(
            "zxing-cpp is required to read booklet codes"
        ) from exc
    return zxingcpp


def read_symbols(gray: np.ndarray) -> List[DecodedSymbol]:
    """Every valid QR and Code 128 symbol in the image, at any rotation."""

    zxingcpp = _zxing()
    # No downscaled passes: at scan resolution a shrunken Code 128 blurs into
    # patterns that can pass its one-symbol check with the wrong digits.
    results = zxingcpp.read_barcodes(
        np.ascontiguousarray(gray),
        formats=zxingcpp.BarcodeFormat.QRCode | zxingcpp.BarcodeFormat.Code128,
        try_rotate=True,
        try_downscale=False,
    )
    symbols = []
    for result in results:
        if not result.valid:
            continue
        position = result.position
        corners = (
            position.top_left,
            position.top_right,
            position.bottom_right,
            position.bottom_left,
        )
        symbols.append(
            DecodedSymbol(
                text=result.text,
                raw_hex=bytes(result.bytes).hex(),
                symbology=result.format.name,
                centre=(
                    sum(corner.x for corner in corners) / 4.0,
                    sum(corner.y for corner in corners) / 4.0,
                ),
            )
        )
    return symbols


def _as_is(crop: np.ndarray) -> np.ndarray:
    return crop


def _enlarged(crop: np.ndarray) -> np.ndarray:
    cv2 = require_cv2()
    return cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)


def _enlarged_binary(crop: np.ndarray) -> np.ndarray:
    cv2 = require_cv2()
    _, binary = cv2.threshold(
        _enlarged(crop), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return binary


# Tried in order on the cropped code area; the name is recorded with the read.
CROP_ATTEMPTS: Tuple[Tuple[str, Callable[[np.ndarray], np.ndarray], float], ...] = (
    ("crop", _as_is, 1.0),
    ("crop_2x", _enlarged, 2.0),
    ("crop_2x_binary", _enlarged_binary, 2.0),
)


def read_region(
    canonical: np.ndarray, region: Region, symbology: str, padding_px: int
) -> Tuple[Optional[DecodedSymbol], List[str], bool]:
    """Read the one expected symbol from its area of a registered page.

    Returns the symbol with its centre in canonical pixels, the attempts made,
    and whether an attempt saw several different symbols of the expected kind.
    """

    height, width = canonical.shape[:2]
    left, top = max(0, region.x - padding_px), max(0, region.y - padding_px)
    right = min(width, region.x + region.width + padding_px)
    bottom = min(height, region.y + region.height + padding_px)
    crop = canonical[top:bottom, left:right]
    tried: List[str] = []
    if crop.size == 0:
        return None, tried, False
    for name, prepare, scale in CROP_ATTEMPTS:
        tried.append(name)
        found = [s for s in read_symbols(prepare(crop)) if s.symbology == symbology]
        if len({symbol.text for symbol in found}) > 1:
            return None, tried, True
        if found:
            symbol = found[0]
            centre = (left + symbol.centre[0] / scale, top + symbol.centre[1] / scale)
            return (
                DecodedSymbol(symbol.text, symbol.raw_hex, symbol.symbology, centre),
                tried,
                False,
            )
    return None, tried, False
