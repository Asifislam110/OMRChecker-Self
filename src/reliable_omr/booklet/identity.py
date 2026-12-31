"""Identifier contract OSM1 and the per-page agreement check.

    page QR      OSM1|P|<serial: 9 digits>|<page: 2 digits>
    page token   <serial: 9 digits><page: 2 digits>          (Code 128)
    booklet QR   OSM1|B|<serial: 9 digits>

Values are compared as the exact strings that were decoded. Nothing is trimmed,
padded, case-folded or converted to a number, so leading zeros are significant.
"""

import re
from typing import List, Optional, Tuple

from src.reliable_omr.booklet.contracts import (
    LabelRead,
    LabelRole,
    PageIdentity,
    SymbolRead,
    SymbolRole,
    hold,
)
from src.reliable_omr.types import ReviewReason


CODE_VERSION = "OSM1"

# ASCII digits only: ``\d`` would also accept digits from other scripts.
_PAGE_QR = re.compile(r"\AOSM1\|P\|([0-9]{9})\|([0-9]{2})\Z")
_PAGE_TOKEN = re.compile(r"\A([0-9]{9})([0-9]{2})\Z")
_BOOKLET_QR = re.compile(r"\AOSM1\|B\|([0-9]{9})\Z")


def parse_page_qr(text: str) -> Optional[Tuple[str, str]]:
    match = _PAGE_QR.match(text)
    return (match.group(1), match.group(2)) if match else None


def parse_page_token(text: str) -> Optional[Tuple[str, str]]:
    match = _PAGE_TOKEN.match(text)
    return (match.group(1), match.group(2)) if match else None


def parse_booklet_qr(text: str) -> Optional[str]:
    match = _BOOKLET_QR.match(text)
    return match.group(1) if match else None


def resolve_page_identity(
    symbols: List[SymbolRead],
    labels: List[LabelRead],
    extra_symbols: Optional[List[SymbolRead]] = None,
) -> Tuple[Optional[PageIdentity], List[ReviewReason]]:
    """Accept an identity only when all three codes and both labels agree.

    A cover also carries the booklet QR a second time; when that read is
    supplied it must repeat the same serial.
    """

    by_role = {symbol.role: symbol for symbol in symbols}
    reasons: List[ReviewReason] = []
    serials: List[str] = []
    pages: List[str] = []

    for role, parse in (
        (SymbolRole.PAGE_QR, parse_page_qr),
        (SymbolRole.PAGE_TOKEN, parse_page_token),
        (SymbolRole.BOOKLET_QR, parse_booklet_qr),
    ):
        symbol = by_role.get(role.value)
        if symbol is None or not symbol.decoded or symbol.text is None:
            reasons.append(
                hold(
                    "symbol_missing",
                    "The {} could not be read".format(_describe(role)),
                    role.value,
                )
            )
            continue
        parsed = parse(symbol.text)
        if parsed is None:
            reasons.append(
                hold(
                    "symbol_not_osm1",
                    "The {} is not a valid {} identifier".format(
                        _describe(role), CODE_VERSION
                    ),
                    role.value,
                )
            )
        elif isinstance(parsed, tuple):
            serials.append(parsed[0])
            pages.append(parsed[1])
        else:
            serials.append(parsed)
    if reasons:
        return None, reasons

    if len(set(serials)) != 1 or len(set(pages)) != 1:
        return None, [
            hold(
                "code_conflict",
                "The three header codes do not identify the same booklet page",
                "page",
            )
        ]
    serial, page = serials[0], pages[0]
    if page == "00":
        return None, [hold("page_out_of_range", "Page 00 is not a valid page", "page")]

    by_label = {label.role: label for label in labels}
    for role, expected, name in (
        (LabelRole.PAGE_LABEL, page, "page number"),
        (LabelRole.BOOKLET_LABEL, serial, "booklet serial"),
    ):
        label = by_label.get(role.value)
        if label is None or not label.read:
            reasons.append(
                hold(
                    "label_unverified",
                    "The printed {} could not be read for verification".format(name),
                    role.value,
                )
            )
        elif label.text != expected:
            reasons.append(
                hold(
                    "label_mismatch",
                    "The printed {} does not match the codes".format(name),
                    role.value,
                )
            )
    for symbol in extra_symbols or []:
        if symbol.role != "cover_qr":
            continue
        if not symbol.decoded or symbol.text is None:
            reasons.append(
                hold("symbol_missing", "The cover booklet QR code could not be read", "cover_qr")
            )
        elif parse_booklet_qr(symbol.text) is None:
            reasons.append(
                hold(
                    "symbol_not_osm1",
                    "The cover booklet QR code is not a valid {} identifier".format(CODE_VERSION),
                    "cover_qr",
                )
            )
        elif parse_booklet_qr(symbol.text) != serial:
            reasons.append(
                hold(
                    "code_conflict",
                    "The cover booklet QR code does not match the header codes",
                    "cover_qr",
                )
            )
    if reasons:
        return None, reasons
    return (
        PageIdentity(
            code_version=CODE_VERSION,
            booklet_serial=serial,
            page_number=int(page),
            page_token=serial + page,
        ),
        [],
    )


def _describe(role: SymbolRole) -> str:
    return {
        SymbolRole.PAGE_QR: "page QR code",
        SymbolRole.PAGE_TOKEN: "page barcode",
        SymbolRole.BOOKLET_QR: "booklet QR code",
    }[role]
