"""Read the identity of scanned answer-booklet pages.

Each page is handled on its own evidence: the four crosses register it, the
three header codes orient and identify it, and the printed labels confirm the
codes. Anything short of full agreement is a hold, never a guess.
"""

import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.reliable_omr.booklet import codes
from src.reliable_omr.booklet.contracts import (
    BookletPageRead,
    LabelRead,
    OtherSymbol,
    PageReadStatus,
    RegistrationDiagnostics,
    SymbolRead,
    hold,
    notice,
)
from src.reliable_omr.booklet.crosses import detect_crosses
from src.reliable_omr.booklet.identity import resolve_page_identity
from src.reliable_omr.booklet.labels import DigitAtlas, read_label
from src.reliable_omr.booklet.layout import BookletLayout, Region, load_booklet_layout
from src.reliable_omr.booklet.registration import (
    Registration,
    candidate_registrations,
    quad_metrics,
    quad_problem,
    rectify,
    side_hint,
)
from src.reliable_omr.imaging import decode_pages, iter_pdf_pages
from src.reliable_omr.types import ReviewReason


MAX_BOOKLET_FILE_PAGES = 400
# Clear space kept around a code area when it is cropped for another attempt.
CROP_PADDING_PT = 4.0

# A symbol assigned to a header role: (decoded symbol on the canonical page, attempt).
_Assigned = Dict[str, Tuple[codes.DecodedSymbol, str]]


class BookletPageReader:
    def __init__(self, layout: Optional[BookletLayout] = None):
        self.layout = layout or load_booklet_layout()
        self._atlas = DigitAtlas.load(self.layout.label_reader.atlas_path)
        self._regions = self.layout.symbol_regions()
        self._tolerance_px = (
            self.layout.tolerances["landmark_error_pt"] * self.layout.px_per_pt
        )

    def read_document(self, data: bytes) -> List[BookletPageRead]:
        """Read every page of an uploaded PDF or image, in file order."""

        if data.startswith(b"%PDF-"):
            # Rasterize only one page at a time, including for long scan batches.
            pages = iter_pdf_pages(data, self.layout.dpi, MAX_BOOKLET_FILE_PAGES, 60_000_000)
        else:
            _, pages = decode_pages(data, self.layout.dpi, MAX_BOOKLET_FILE_PAGES)
        return [self.read_page(page, index) for index, page in enumerate(pages)]

    def read_page(self, gray: np.ndarray, source_index: int = 0) -> BookletPageRead:
        return self._read_page(gray, source_index)

    def read_registered_page(self, gray: np.ndarray, source_index: int = 0):
        """Offline evidence only. Return the same full warp used for header verification."""
        from src.reliable_omr.booklet.registered import RegisteredPage

        frames = []
        read = self._read_page(gray, source_index, frames)
        return RegisteredPage._capture(gray, read, frames[0] if frames else None)

    def _read_page(self, gray, source_index, frames=None):
        started = time.perf_counter()
        layout = self.layout
        diagnostics = RegistrationDiagnostics(
            method="none",
            source_size_px=[int(gray.shape[1]), int(gray.shape[0])],
            canonical_size_px=list(layout.canonical_size_px),
        )
        raw_symbols = codes.read_symbols(gray)

        def finish(
            reasons: List[ReviewReason],
            symbols: Optional[List[SymbolRead]] = None,
            labels=None,
            other: Optional[List[OtherSymbol]] = None,
            identity=None,
        ) -> BookletPageRead:
            blocked = any(reason.severity == "error" for reason in reasons)
            accepted = identity if not blocked else None
            return BookletPageRead(
                source_index=source_index,
                layout_version=layout.version_tag,
                status=PageReadStatus.READ if accepted else PageReadStatus.HOLD,
                identity=accepted,
                side=("odd" if accepted.page_number % 2 else "even") if accepted else None,
                registration=diagnostics,
                symbols=symbols if symbols is not None else self._unread_symbols(),
                labels=labels or [],
                extra_symbols=[],
                other_symbols=(
                    other
                    if other is not None
                    else [_other(symbol, None) for symbol in raw_symbols]
                ),
                reasons=reasons,
                processing_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )

        detection = detect_crosses(gray, layout)
        diagnostics.cross_centres_px = {
            corner: [round(value, 2) for value in mark.centre]
            for corner, mark in detection.marks.items()
        }
        diagnostics.cross_scores = {
            corner: round(mark.score, 4) for corner, mark in detection.marks.items()
        }
        if not detection.complete:
            return finish(
                [
                    hold("cross_missing", message, corner)
                    for corner, message in detection.rejected.items()
                ]
            )
        centres = detection.centres()
        metrics = quad_metrics(centres)
        diagnostics.quad_metrics = {name: round(v, 5) for name, v in metrics.items()}
        problem = quad_problem(metrics, layout)
        if problem:
            return finish([hold("cross_geometry_invalid", problem, "page")])

        chosen = self._choose_orientation(
            gray, raw_symbols, candidate_registrations(centres, metrics, layout), full=frames is not None
        )
        if isinstance(chosen, ReviewReason):
            return finish([chosen])
        registration, canonical, assigned, ambiguous_roles = chosen
        if frames is not None:
            frames.append(canonical)
        diagnostics.method = "four_cross_homography"
        diagnostics.rotation_degrees = registration.rotation_degrees
        diagnostics.transform = registration.transform.round(8).tolist()
        diagnostics.physical_side_hint = side_hint(
            (gray.shape[1], gray.shape[0]), registration, layout
        )

        reasons: List[ReviewReason] = [
            hold(
                "symbol_ambiguous",
                "More than one different code was found in this code area",
                role,
            )
            for role in ambiguous_roles
        ]
        symbols = []
        for region, symbology in self._regions:
            read = self._symbol_read(region, symbology, assigned.get(region.role))
            symbols.append(read)
            if (
                read.centre_error_pt is not None
                and read.centre_error_pt > layout.tolerances["landmark_error_pt"]
            ):
                reasons.append(
                    hold(
                        "registration_landmark_mismatch",
                        "The code is {:.1f} pt from its printed position".format(
                            read.centre_error_pt
                        ),
                        region.role,
                    )
                )
        labels = [
            read_label(canonical, region, digits, self._atlas, layout)
            for region, digits in layout.label_regions()
        ]
        identity, identity_reasons = resolve_page_identity(symbols, labels)
        reasons.extend(identity_reasons)

        extra: List[SymbolRead] = []
        if identity is not None and identity.page_number == self.layout.cover_page:
            extra, extra_reasons = self._read_cover(gray, registration, identity, canonical if frames is not None else None)
            reasons.extend(extra_reasons)

        if identity is not None and diagnostics.physical_side_hint is not None:
            side = "odd" if identity.page_number % 2 else "even"
            if side != diagnostics.physical_side_hint:
                reasons.append(
                    notice(
                        "side_hint_mismatch",
                        "The artwork position suggests the {} side".format(
                            diagnostics.physical_side_hint
                        ),
                        "page",
                    )
                )
        known = list(self._regions) + self.layout.cover_symbol_regions()
        other = [
            found
            for found in (_other(symbol, registration) for symbol in raw_symbols)
            if not any(
                region.contains(*found.centre_px, self._tolerance_px)
                for region, _ in known
            )
        ]
        read = finish(reasons, symbols, labels, other, identity)
        read.extra_symbols = extra
        return read

    def _read_cover(
        self, gray: np.ndarray, registration: Registration, identity, canonical=None
    ) -> Tuple[List[SymbolRead], List[ReviewReason]]:
        """Read the extra booklet QR on the cover; it must repeat the header serial."""

        regions = self.layout.cover_symbol_regions()
        if not regions:
            return [], []
        pad = int(round(CROP_PADDING_PT * self.layout.px_per_pt))
        height = max(region.y + region.height for region, _ in regions) + pad
        if canonical is None:
            canonical = rectify(gray, registration, self.layout, height)
        reads: List[SymbolRead] = []
        reasons: List[ReviewReason] = []
        expected = "OSM1|B|{}".format(identity.booklet_serial)
        for region, symbology in regions:
            symbol, tried, conflicting = codes.read_region(
                canonical, region, symbology, pad
            )
            if conflicting:
                reads.append(self._symbol_read(region, symbology, None))
                reasons.append(
                    hold(
                        "symbol_ambiguous",
                        "More than one different code was found in the cover code area",
                        region.role,
                    )
                )
                continue
            found = (symbol, tried[-1]) if symbol is not None else None
            read = self._symbol_read(region, symbology, found)
            reads.append(read)
            if not read.decoded:
                reasons.append(
                    hold(
                        "symbol_missing",
                        "The cover booklet QR code could not be read",
                        region.role,
                    )
                )
            elif read.text != expected:
                reasons.append(
                    hold(
                        "code_conflict",
                        "The cover booklet QR code does not match the header codes",
                        region.role,
                    )
                )
            elif (
                read.centre_error_pt is not None
                and read.centre_error_pt > self.layout.tolerances["landmark_error_pt"]
            ):
                reasons.append(
                    hold(
                        "registration_landmark_mismatch",
                        "The cover code is {:.1f} pt from its printed position".format(
                            read.centre_error_pt
                        ),
                        region.role,
                    )
                )
        return reads, reasons

    def _choose_orientation(self, gray, raw_symbols, candidates, full=False):
        """Pick the rotation under which the header codes sit in their printed places."""

        header_height = self.layout.header_height_px()
        attempts = []
        for registration in candidates:
            assigned, ambiguous = self._assign_raw(raw_symbols, registration)
            attempts.append((registration, assigned, ambiguous))
        # Codes already read on the raw page usually settle the rotation. Only
        # when they are silent is each candidate resampled and read again.
        if not any(assigned or ambiguous for _, assigned, ambiguous in attempts):
            for index, (registration, assigned, ambiguous) in enumerate(attempts):
                canonical = rectify(gray, registration, self.layout, header_height)
                attempts[index] = (
                    registration,
                    *self._read_missing(canonical, assigned, ambiguous),
                )
        supported = [a for a in attempts if a[1] or a[2]]
        if not supported:
            return hold(
                "orientation_unresolved",
                "No header code could be read, so the page rotation is unknown",
                "page",
            )
        if len(supported) > 1:
            return hold(
                "orientation_ambiguous",
                "Header codes were found at both ends of the page",
                "page",
            )
        registration, assigned, ambiguous = supported[0]
        canonical = rectify(gray, registration, self.layout, None if full else header_height)
        assigned, ambiguous = self._read_missing(canonical, assigned, ambiguous)
        return registration, canonical, assigned, ambiguous

    def _assign_raw(
        self, raw_symbols: List[codes.DecodedSymbol], registration: Registration
    ) -> Tuple[_Assigned, List[str]]:
        """Match symbols read on the raw page to header code areas."""

        assigned: _Assigned = {}
        ambiguous: List[str] = []
        if not raw_symbols:
            return assigned, ambiguous
        mapped = registration.to_canonical(
            np.asarray([symbol.centre for symbol in raw_symbols], dtype=np.float64)
        )
        for region, symbology in self._regions:
            inside = [
                (symbol, (float(x), float(y)))
                for symbol, (x, y) in zip(raw_symbols, mapped)
                if symbol.symbology == symbology
                and region.contains(x, y, self._tolerance_px)
            ]
            if len({symbol.text for symbol, _ in inside}) > 1:
                ambiguous.append(region.role)
            elif inside:
                symbol, centre = inside[0]
                assigned[region.role] = (
                    codes.DecodedSymbol(
                        symbol.text, symbol.raw_hex, symbol.symbology, centre
                    ),
                    "raw_page",
                )
        return assigned, ambiguous

    def _read_missing(
        self, canonical: np.ndarray, assigned: _Assigned, ambiguous: List[str]
    ) -> Tuple[_Assigned, List[str]]:
        """Retry every unread code area on the registered page."""

        assigned, ambiguous = dict(assigned), list(ambiguous)
        padding = int(round(CROP_PADDING_PT * self.layout.px_per_pt))
        for region, symbology in self._regions:
            if region.role in assigned or region.role in ambiguous:
                continue
            symbol, tried, conflicting = codes.read_region(
                canonical, region, symbology, padding
            )
            if conflicting:
                ambiguous.append(region.role)
            elif symbol is not None:
                assigned[region.role] = (symbol, tried[-1])
        return assigned, ambiguous

    def _symbol_read(
        self,
        region: Region,
        symbology: str,
        found: Optional[Tuple[codes.DecodedSymbol, str]],
    ) -> SymbolRead:
        attempts = ["raw_page"] + [name for name, _, _ in codes.CROP_ATTEMPTS]
        if found is None:
            return SymbolRead(
                role=region.role,
                expected_symbology=symbology,
                decoded=False,
                text=None,
                raw_hex=None,
                symbology=None,
                region_px=region.as_list(),
                centre_px=None,
                centre_error_pt=None,
                attempt=None,
                attempts_tried=attempts,
            )
        symbol, attempt = found
        expected_x, expected_y = region.centre
        dx, dy = symbol.centre[0] - expected_x, symbol.centre[1] - expected_y
        # A linear code is read along scan lines, so only its position along
        # the bars is a landmark; across them any line through it is valid.
        error_px = float(np.hypot(dx, dy)) if symbology == "QRCode" else abs(dx)
        return SymbolRead(
            role=region.role,
            expected_symbology=symbology,
            decoded=True,
            text=symbol.text,
            raw_hex=symbol.raw_hex,
            symbology=symbol.symbology,
            region_px=region.as_list(),
            centre_px=[round(symbol.centre[0], 2), round(symbol.centre[1], 2)],
            centre_error_pt=round(error_px / self.layout.px_per_pt, 3),
            attempt=attempt,
            attempts_tried=attempts[: attempts.index(attempt) + 1],
        )

    def _unread_symbols(self) -> List[SymbolRead]:
        return [
            self._symbol_read(region, symbology, None)
            for region, symbology in self._regions
        ]


def _other(
    symbol: codes.DecodedSymbol, registration: Optional[Registration]
) -> OtherSymbol:
    centre = None
    if registration is not None:
        x, y = registration.to_canonical(np.asarray([symbol.centre]))[0]
        centre = [round(float(x), 2), round(float(y), 2)]
    return OtherSymbol(
        text=symbol.text,
        raw_hex=symbol.raw_hex,
        symbology=symbol.symbology,
        source_centre_px=[round(symbol.centre[0], 2), round(symbol.centre[1], 2)],
        centre_px=centre,
    )
