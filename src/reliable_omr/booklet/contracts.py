"""Observations returned by the booklet page reader.

The reader reports what is printed on a page and whether the page is internally
consistent. It never consults a registry: deciding whether an identity is
issued, revoked or in scope belongs to the caller.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from src.reliable_omr.types import ReviewReason, result_to_dict


class PageReadStatus(str, Enum):
    READ = "read"
    HOLD = "hold"


class SymbolRole(str, Enum):
    PAGE_QR = "page_qr"
    PAGE_TOKEN = "page_token"
    BOOKLET_QR = "booklet_qr"
    COVER_QR = "cover_qr"


class LabelRole(str, Enum):
    PAGE_LABEL = "page_label"
    BOOKLET_LABEL = "booklet_label"


@dataclass
class SymbolRead:
    role: str
    expected_symbology: str
    decoded: bool
    # Exactly the decoded characters; never trimmed, padded or converted.
    text: Optional[str]
    raw_hex: Optional[str]
    symbology: Optional[str]
    region_px: List[int]
    centre_px: Optional[List[float]]
    centre_error_pt: Optional[float]
    attempt: Optional[str]
    attempts_tried: List[str] = field(default_factory=list)


@dataclass
class OtherSymbol:
    """A symbol found outside the three header code areas."""

    text: str
    raw_hex: str
    symbology: str
    source_centre_px: List[float]
    # Position on the registered page; absent when the page is not registered.
    centre_px: Optional[List[float]]


@dataclass
class LabelRead:
    role: str
    read: bool
    text: Optional[str]
    expected_digits: int
    glyph_scores: List[float]
    glyph_margins: List[float]
    region_px: List[int]


@dataclass
class RegistrationDiagnostics:
    method: str
    source_size_px: List[int]
    canonical_size_px: List[int]
    cross_centres_px: Dict[str, List[float]] = field(default_factory=dict)
    cross_scores: Dict[str, float] = field(default_factory=dict)
    quad_metrics: Dict[str, float] = field(default_factory=dict)
    rotation_degrees: Optional[int] = None
    transform: Optional[List[List[float]]] = None
    physical_side_hint: Optional[str] = None


@dataclass
class PageIdentity:
    code_version: str
    booklet_serial: str
    page_number: int
    page_token: str


@dataclass
class BookletPageRead:
    # Position in the uploaded file. Evidence only; never the page identity.
    source_index: int
    layout_version: str
    status: PageReadStatus
    identity: Optional[PageIdentity]
    # Side given by the page number in the codes; absent without an identity.
    side: Optional[str]
    registration: RegistrationDiagnostics
    symbols: List[SymbolRead]
    labels: List[LabelRead]
    # Codes printed outside the header, such as the extra booklet QR on a cover.
    extra_symbols: List[SymbolRead]
    other_symbols: List[OtherSymbol]
    reasons: List[ReviewReason]
    processing_ms: float

    def symbol(self, role: SymbolRole) -> Optional[SymbolRead]:
        return next((s for s in self.symbols if s.role == role.value), None)

    def label(self, role: LabelRole) -> Optional[LabelRead]:
        return next((l for l in self.labels if l.role == role.value), None)

    def to_dict(self) -> Dict[str, Any]:
        return result_to_dict(self)


def hold(code: str, message: str, scope: str) -> ReviewReason:
    """A blocking reason: the page must go to quality control."""

    return ReviewReason(code=code, message=message, scope=scope, severity="error")


def notice(code: str, message: str, scope: str) -> ReviewReason:
    """A non-blocking observation worth showing to a reviewer."""

    return ReviewReason(code=code, message=message, scope=scope, severity="review")
