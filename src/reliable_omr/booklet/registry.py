"""Issued-booklet lookup.

A page identity means nothing until an issuance record confirms it. This module
holds such records in memory, loaded from an issuance manifest; the backend
registry replaces the manifest as the source, not these checks.
"""

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

from src.reliable_omr.booklet.contracts import PageIdentity, hold
from src.reliable_omr.booklet.identity import CODE_VERSION
from src.reliable_omr.types import ReviewReason


STATUS_ISSUED = "issued"
_SERIAL = re.compile(r"\A[0-9]{9}\Z")


class RegistryError(ValueError):
    """Raised when an issuance manifest is malformed or contradicts itself."""


@dataclass(frozen=True)
class RegisteredBooklet:
    booklet_serial: str
    template_code: str
    status: str
    page_count: int
    test_only: bool
    exam_code: Optional[str]
    page_tokens: Tuple[str, ...]


@dataclass(frozen=True)
class ScanContext:
    """What the uploader declared about a batch; unset fields are not checked."""

    template_code: Optional[str] = None
    exam_code: Optional[str] = None
    allow_test_only: bool = False
    allow_multiple_booklets: bool = False


class BookletRegistry:
    def __init__(self, booklets: List[RegisteredBooklet]):
        self._by_serial: Dict[str, RegisteredBooklet] = {}
        tokens = set()
        for booklet in booklets:
            if booklet.booklet_serial in self._by_serial:
                raise RegistryError(
                    "Booklet {} is issued twice".format(booklet.booklet_serial)
                )
            if tokens.intersection(booklet.page_tokens):
                raise RegistryError("A page token is issued twice")
            tokens.update(booklet.page_tokens)
            self._by_serial[booklet.booklet_serial] = booklet

    @classmethod
    def from_manifest(cls, manifest: Mapping[str, Any]) -> "BookletRegistry":
        if manifest.get("codeVersion") != CODE_VERSION:
            raise RegistryError("The manifest is not for identifier version OSM1")
        try:
            booklets = [_booklet(entry) for entry in manifest["booklets"]]
        except (KeyError, TypeError) as exc:
            raise RegistryError("The manifest is incomplete: {}".format(exc)) from exc
        return cls(booklets)

    def __len__(self) -> int:
        return len(self._by_serial)

    def find(self, booklet_serial: str) -> Optional[RegisteredBooklet]:
        """Exact, case-sensitive lookup; the serial is never normalised."""

        return self._by_serial.get(booklet_serial)

    def check_page(
        self, identity: PageIdentity, context: ScanContext
    ) -> List[ReviewReason]:
        """Reasons this page identity cannot be accepted; empty when it can."""

        booklet = self.find(identity.booklet_serial)
        if booklet is None:
            return [
                hold("unknown_booklet", "This booklet serial was never issued", "booklet")
            ]
        reasons = []
        if booklet.status != STATUS_ISSUED:
            reasons.append(
                hold(
                    "booklet_not_usable",
                    "This booklet is marked '{}'".format(booklet.status),
                    "booklet",
                )
            )
        if identity.page_token not in booklet.page_tokens:
            reasons.append(
                hold(
                    "page_not_issued",
                    "Page {} was not issued for this booklet of {} pages".format(
                        identity.page_number, booklet.page_count
                    ),
                    "page",
                )
            )
        if context.template_code and context.template_code != booklet.template_code:
            reasons.append(
                hold(
                    "wrong_template",
                    "This booklet is a {} booklet".format(booklet.template_code),
                    "booklet",
                )
            )
        if context.exam_code and context.exam_code != booklet.exam_code:
            reasons.append(
                hold("wrong_exam", "This booklet was issued for another exam", "booklet")
            )
        if booklet.test_only and not context.allow_test_only:
            reasons.append(
                hold(
                    "test_only_booklet",
                    "This is a test booklet and cannot be used for an exam",
                    "booklet",
                )
            )
        return reasons


def _booklet(entry: Mapping[str, Any]) -> RegisteredBooklet:
    serial = entry["bookletSerial"]
    if not isinstance(serial, str) or not _SERIAL.match(serial):
        raise RegistryError("Booklet serial {!r} is not nine digits".format(serial))
    tokens = []
    for index, page in enumerate(entry["pages"], start=1):
        label = "{:02d}".format(index)
        expected = {
            "pageNumber": index,
            "pageLabel": label,
            "pageToken": serial + label,
            "pageQrPayload": "{}|P|{}|{}".format(CODE_VERSION, serial, label),
        }
        if any(page.get(name) != value for name, value in expected.items()):
            raise RegistryError(
                "Booklet {} page {} does not follow the issued sequence".format(
                    serial, index
                )
            )
        tokens.append(page["pageToken"])
    if (
        not 1 <= len(tokens) <= 99
        or entry["expectedPageCount"] != len(tokens)
        or entry["bookletQrPayload"] != "{}|B|{}".format(CODE_VERSION, serial)
    ):
        raise RegistryError("Booklet {} is inconsistent".format(serial))
    return RegisteredBooklet(
        booklet_serial=serial,
        template_code=str(entry["templateCode"]),
        status=str(entry["status"]),
        page_count=len(tokens),
        test_only=bool(entry["testOnly"]),
        exam_code=entry.get("examCode"),
        page_tokens=tuple(tokens),
    )
