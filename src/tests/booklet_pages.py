"""Synthetic booklet pages for unit tests.

These pages carry only what the identity reader looks at: four crosses, three
header codes and two printed labels, placed from the booklet layout. They are
unit-test inputs, not evidence about the printed booklets.
"""

from typing import Optional

import numpy as np

from src.reliable_omr.booklet.contracts import (
    BookletPageRead,
    PageIdentity,
    PageReadStatus,
    RegistrationDiagnostics,
)
from src.reliable_omr.booklet.crosses import cross_template
from src.reliable_omr.booklet.labels import DigitAtlas
from src.reliable_omr.booklet.layout import BookletLayout
from src.reliable_omr.opencv import require_cv2


SERIAL = "000900101"
# Text anchors of the printed labels: (centre x, baseline y) in points.
LABEL_ANCHORS_PT = {"page_label": (95.2921, 100.5), "booklet_label": (518.7059, 100.5)}
ATLAS_BASELINE_PADDING_PT = 0.75


def manifest(*serials: str, pages: int = 4, template: str = "BISE-SGD-MATRIC-MATH-34"):
    """An issuance manifest with ``pages`` pages per booklet."""

    return {
        "manifestVersion": 1,
        "codeVersion": "OSM1",
        "booklets": [
            {
                "bookletSerial": serial,
                "templateCode": template,
                "status": "issued",
                "testOnly": True,
                "expectedPageCount": pages,
                "bookletQrPayload": "OSM1|B|{}".format(serial),
                "pages": [
                    {
                        "pageNumber": number,
                        "pageLabel": "{:02d}".format(number),
                        "pageToken": "{}{:02d}".format(serial, number),
                        "pageQrPayload": "OSM1|P|{}|{:02d}".format(serial, number),
                    }
                    for number in range(1, pages + 1)
                ],
            }
            for serial in (serials or (SERIAL,))
        ],
    }


def page_read(serial: str, page: int, source_index: int) -> BookletPageRead:
    """A successful page read, for tests that start after image reading."""

    return BookletPageRead(
        source_index=source_index,
        layout_version="test@1",
        status=PageReadStatus.READ,
        identity=PageIdentity("OSM1", serial, page, "{}{:02d}".format(serial, page)),
        side="odd" if page % 2 else "even",
        registration=RegistrationDiagnostics("test", [0, 0], [0, 0]),
        symbols=[],
        labels=[],
        extra_symbols=[],
        other_symbols=[],
        reasons=[],
        processing_ms=0.0,
    )


def render_page(
    layout: BookletLayout,
    page: int = 1,
    serial: str = SERIAL,
    page_qr: Optional[str] = None,
    page_token: Optional[str] = None,
    booklet_qr: Optional[str] = None,
    page_label: Optional[str] = None,
    booklet_label: Optional[str] = None,
) -> np.ndarray:
    """Draw one page; any header element can be overridden or, with "", left out."""

    import zxingcpp

    cv2 = require_cv2()
    label = "{:02d}".format(page)
    side = "odd" if page % 2 else "even"
    scale = layout.px_per_pt
    shift = 0 if side == "odd" else -int(round(layout.even_side_shift_pt * scale))
    width, height = layout.canonical_size_px
    canvas = np.full((height, width), 255, dtype=np.uint8)

    cross = cross_template(layout, scale)
    half = cross.shape[0] // 2
    for x, y in layout.cross_centres_px(side):
        left, top = int(round(x)) - half, int(round(y)) - half
        canvas[top : top + cross.shape[0], left : left + cross.shape[1]] = cross

    texts = {
        "page_qr": "OSM1|P|{}|{}".format(serial, label) if page_qr is None else page_qr,
        "page_token": serial + label if page_token is None else page_token,
        "booklet_qr": "OSM1|B|{}".format(serial) if booklet_qr is None else booklet_qr,
    }
    for region, symbology in layout.symbol_regions():
        if not texts[region.role]:
            continue
        if symbology == "QRCode":
            modules = np.array(
                zxingcpp.write_barcode(zxingcpp.BarcodeFormat.QRCode, texts[region.role], 0, 0, 0, 0)
            )
            unit = int(region.width * 0.78) // modules.shape[1]
            symbol = np.kron(modules, np.ones((unit, unit), dtype=np.uint8))
        else:
            bars = np.array(
                zxingcpp.write_barcode(zxingcpp.BarcodeFormat.Code128, texts[region.role], 0, 1, 0)
            )[:1]
            unit = region.width // (bars.shape[1] + 20)
            symbol = np.kron(bars, np.ones((region.height - 16, unit), dtype=np.uint8))
        left = region.x + shift + (region.width - symbol.shape[1]) // 2
        top = region.y + (region.height - symbol.shape[0]) // 2
        canvas[top : top + symbol.shape[0], left : left + symbol.shape[1]] = symbol

    if page == layout.cover_page:
        for region, _ in layout.cover_symbol_regions():
            modules = np.array(
                zxingcpp.write_barcode(
                    zxingcpp.BarcodeFormat.QRCode, "OSM1|B|{}".format(serial), 0, 0, 0, 0
                )
            )
            unit = int(region.width * 0.78) // modules.shape[1]
            symbol = np.kron(modules, np.ones((unit, unit), dtype=np.uint8))
            left = region.x + (region.width - symbol.shape[1]) // 2
            top = region.y + (region.height - symbol.shape[0]) // 2
            canvas[top : top + symbol.shape[0], left : left + symbol.shape[1]] = symbol

    atlas = DigitAtlas.load(layout.label_reader.atlas_path)
    advance = layout.label_reader.advance_pt * scale
    glyph_height = atlas.glyphs[0].shape[0]
    for role, text in (
        ("page_label", label if page_label is None else page_label),
        ("booklet_label", serial if booklet_label is None else booklet_label),
    ):
        centre_pt, baseline_pt = LABEL_ANCHORS_PT[role]
        top = int(round((baseline_pt + ATLAS_BASELINE_PADDING_PT) * scale)) - glyph_height
        start = centre_pt * scale - len(text) * advance / 2.0 + shift
        for index, digit in enumerate(text):
            glyph = atlas.glyphs[int(digit)]
            left = int(round(start + index * advance))
            canvas[top : top + glyph_height, left : left + glyph.shape[1]] = glyph
    return cv2.GaussianBlur(canvas, (0, 0), 0.6)
