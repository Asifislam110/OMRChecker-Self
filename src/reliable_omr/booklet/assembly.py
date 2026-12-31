"""Group read pages into booklets and decide whether a batch is complete.

Pages are placed by the identity printed on them, never by their position in
the upload, so a shuffled scan assembles correctly. Anything that cannot be
placed with certainty holds the whole batch for quality control.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence

from src.reliable_omr.booklet.contracts import BookletPageRead, hold, notice
from src.reliable_omr.booklet.registry import BookletRegistry, ScanContext
from src.reliable_omr.types import ReviewReason, result_to_dict


class AssemblyStatus(str, Enum):
    COMPLETE = "complete"
    HOLD = "hold"


@dataclass
class HeldPage:
    source_index: int
    reasons: List[ReviewReason]


@dataclass
class AssembledBooklet:
    booklet_serial: str
    template_code: str
    expected_page_count: int
    status: AssemblyStatus
    # Source index of each page, in page-number order (first copy only).
    page_sources: Dict[int, int]
    missing_pages: List[int]
    # Page number -> every source index that carries it, when more than one.
    duplicate_pages: Dict[int, List[int]]
    reasons: List[ReviewReason] = field(default_factory=list)


@dataclass
class BatchAssembly:
    status: AssemblyStatus
    booklets: List[AssembledBooklet]
    held_pages: List[HeldPage]
    reasons: List[ReviewReason]

    def to_dict(self) -> Dict[str, Any]:
        return result_to_dict(self)


def assemble_batch(
    pages: Sequence[BookletPageRead],
    registry: BookletRegistry,
    context: ScanContext,
    page_digests: Optional[Sequence[str]] = None,
) -> BatchAssembly:
    """Place every page, or explain why the batch must be held.

    ``page_digests`` are content hashes of the page images in upload order; they
    only refine the wording of duplicate findings.
    """

    held: List[HeldPage] = []
    grouped: Dict[str, Dict[int, List[int]]] = {}
    upload_order: List[tuple] = []
    for page in pages:
        reasons = [r for r in page.reasons if r.severity == "error"]
        if page.identity is None:
            held.append(HeldPage(page.source_index, reasons))
            continue
        reasons = registry.check_page(page.identity, context)
        if reasons:
            held.append(HeldPage(page.source_index, reasons))
            continue
        identity = page.identity
        grouped.setdefault(identity.booklet_serial, {}).setdefault(
            identity.page_number, []
        ).append(page.source_index)
        upload_order.append((identity.booklet_serial, identity.page_number))

    booklets = [
        _assemble_booklet(serial, grouped[serial], registry, page_digests)
        for serial in sorted(grouped)
    ]
    reasons: List[ReviewReason] = []
    if held:
        reasons.append(
            hold(
                "unresolved_pages",
                "{} page(s) could not be placed in a booklet".format(len(held)),
                "batch",
            )
        )
    if len(booklets) > 1 and not context.allow_multiple_booklets:
        reasons.append(
            hold(
                "mixed_booklets",
                "Pages of {} different booklets were uploaded together".format(
                    len(booklets)
                ),
                "batch",
            )
        )
    if upload_order != sorted(upload_order):
        reasons.append(
            notice(
                "pages_reordered",
                "Pages were not uploaded in order and have been sorted by their codes",
                "batch",
            )
        )
    complete = (
        bool(booklets)
        and not any(reason.severity == "error" for reason in reasons)
        and all(booklet.status == AssemblyStatus.COMPLETE for booklet in booklets)
    )
    return BatchAssembly(
        status=AssemblyStatus.COMPLETE if complete else AssemblyStatus.HOLD,
        booklets=booklets,
        held_pages=held,
        reasons=reasons,
    )


def _assemble_booklet(
    serial: str,
    sources_by_page: Dict[int, List[int]],
    registry: BookletRegistry,
    page_digests: Optional[Sequence[str]],
) -> AssembledBooklet:
    registered = registry.find(serial)
    assert registered is not None  # only registered pages are grouped
    missing = [
        number
        for number in range(1, registered.page_count + 1)
        if number not in sources_by_page
    ]
    duplicates = {
        number: sources
        for number, sources in sorted(sources_by_page.items())
        if len(sources) > 1
    }
    reasons = []
    if missing:
        reasons.append(
            hold(
                "missing_pages",
                "{} of {} pages are missing".format(len(missing), registered.page_count),
                "booklet",
            )
        )
    for number, sources in duplicates.items():
        identical = page_digests is not None and (
            len({page_digests[index] for index in sources}) == 1
        )
        reasons.append(
            hold(
                "duplicate_page",
                "Page {} was uploaded {} times ({})".format(
                    number,
                    len(sources),
                    "identical images" if identical else "different images",
                ),
                "page",
            )
        )
    return AssembledBooklet(
        booklet_serial=serial,
        template_code=registered.template_code,
        expected_page_count=registered.page_count,
        status=AssemblyStatus.HOLD if reasons else AssemblyStatus.COMPLETE,
        page_sources={
            number: sources[0] for number, sources in sorted(sources_by_page.items())
        },
        missing_pages=missing,
        duplicate_pages=duplicates,
        reasons=reasons,
    )
