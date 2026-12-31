import copy

import pytest

from src.reliable_omr.booklet.assembly import AssemblyStatus, assemble_batch
from src.reliable_omr.booklet.contracts import PageReadStatus, hold
from src.reliable_omr.booklet.registry import BookletRegistry, RegistryError, ScanContext
from src.tests.booklet_pages import SERIAL, manifest, page_read

OTHER = "000900102"
TEST_BATCH = ScanContext(allow_test_only=True)


def registry(*serials, **changes):
    data = manifest(*serials)
    data["booklets"][0].update(changes)
    return BookletRegistry.from_manifest(data)


def reads(serial=SERIAL, pages=(1, 2, 3, 4), start=0):
    return [page_read(serial, number, start + i) for i, number in enumerate(pages)]


def codes(reasons):
    return [reason.code for reason in reasons]


def check(identity_page, reg=None, context=TEST_BATCH, serial=SERIAL):
    identity = page_read(serial, identity_page, 0).identity
    return codes((reg or registry()).check_page(identity, context))


def test_issued_page_is_accepted():
    assert check(4) == []


def test_lookup_is_exact_text():
    reg = registry()

    assert reg.find("000900101") is not None
    assert reg.find("900101") is None
    assert reg.find("000900101 ") is None


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({"serial": "000512001"}, ["unknown_booklet"]),  # the sample artwork serial
        ({"identity_page": 5}, ["page_not_issued"]),
        ({"reg": registry(status="revoked")}, ["booklet_not_usable"]),
        ({"reg": registry(status="void")}, ["booklet_not_usable"]),
        (
            {"context": ScanContext("BISE-SGD-MATRIC-SCIENCE-26", allow_test_only=True)},
            ["wrong_template"],
        ),
        (
            {"context": ScanContext(exam_code="EXAM-B", allow_test_only=True)},
            ["wrong_exam"],
        ),
        ({"context": ScanContext()}, ["test_only_booklet"]),
    ],
)
def test_pages_outside_the_issuance_are_refused(kwargs, expected):
    assert check(**{"identity_page": 1, **kwargs}) == expected


@pytest.mark.parametrize(
    "damage",
    [
        lambda m: m.update(codeVersion="OSM2"),
        lambda m: m["booklets"].append(copy.deepcopy(m["booklets"][0])),
        lambda m: m["booklets"][0].update(bookletSerial="900101"),
        lambda m: m["booklets"][0].update(bookletSerial=900101),
        lambda m: m["booklets"][0].update(expectedPageCount=5),
        lambda m: m["booklets"][0].update(bookletQrPayload="OSM1|B|000900109"),
        lambda m: m["booklets"][0]["pages"][1].update(pageToken="00090010103"),
        lambda m: m["booklets"][0]["pages"][1].update(pageLabel="2"),
        lambda m: m["booklets"][0].pop("pages"),
    ],
)
def test_inconsistent_manifest_is_rejected(damage):
    data = manifest()
    damage(data)

    with pytest.raises(RegistryError):
        BookletRegistry.from_manifest(data)


def test_complete_booklet_in_order():
    batch = assemble_batch(reads(), registry(), TEST_BATCH)

    assert batch.status == AssemblyStatus.COMPLETE
    assert batch.reasons == [] and batch.held_pages == []
    assert batch.booklets[0].page_sources == {1: 0, 2: 1, 3: 2, 4: 3}


def test_shuffled_pages_are_placed_by_their_codes():
    batch = assemble_batch(reads(pages=(3, 1, 4, 2)), registry(), TEST_BATCH)

    assert batch.status == AssemblyStatus.COMPLETE
    assert batch.booklets[0].page_sources == {1: 1, 2: 3, 3: 0, 4: 2}
    assert [(r.code, r.severity) for r in batch.reasons] == [("pages_reordered", "review")]


def test_missing_page_holds_the_booklet():
    batch = assemble_batch(reads(pages=(1, 2, 4)), registry(), TEST_BATCH)

    assert batch.status == AssemblyStatus.HOLD
    assert batch.booklets[0].missing_pages == [3]
    assert codes(batch.booklets[0].reasons) == ["missing_pages"]


@pytest.mark.parametrize(
    "digests, wording",
    [(None, "different images"), (list("abcdc"), "identical images"), (list("abcde"), "different images")],
)
def test_duplicate_page_holds_the_booklet(digests, wording):
    batch = assemble_batch(reads(pages=(1, 2, 3, 4, 3)), registry(), TEST_BATCH, digests)

    booklet = batch.booklets[0]
    assert batch.status == AssemblyStatus.HOLD
    assert booklet.duplicate_pages == {3: [2, 4]}
    assert codes(booklet.reasons) == ["duplicate_page"]
    assert wording in booklet.reasons[0].message


def test_mixed_booklets_are_held_unless_the_batch_allows_them():
    pages = reads() + reads(OTHER, start=4)
    reg = registry(SERIAL, OTHER)

    held = assemble_batch(pages, reg, TEST_BATCH)
    allowed = assemble_batch(
        pages, reg, ScanContext(allow_test_only=True, allow_multiple_booklets=True)
    )

    assert held.status == AssemblyStatus.HOLD and codes(held.reasons) == ["mixed_booklets"]
    assert [b.status for b in held.booklets] == [AssemblyStatus.COMPLETE] * 2
    assert allowed.status == AssemblyStatus.COMPLETE
    assert [b.booklet_serial for b in allowed.booklets] == [SERIAL, OTHER]


def test_interleaved_booklets_are_separated():
    pages = [
        page_read(serial, number, index)
        for index, (serial, number) in enumerate(
            (s, n) for n in (1, 2, 3, 4) for s in (OTHER, SERIAL)
        )
    ]
    batch = assemble_batch(
        pages,
        registry(SERIAL, OTHER),
        ScanContext(allow_test_only=True, allow_multiple_booklets=True),
    )

    assert batch.status == AssemblyStatus.COMPLETE
    assert batch.booklets[0].page_sources == {1: 1, 2: 3, 3: 5, 4: 7}
    assert batch.booklets[1].page_sources == {1: 0, 2: 2, 3: 4, 4: 6}


def test_unread_and_unknown_pages_hold_the_batch():
    unread = page_read(SERIAL, 2, 1)
    unread.status, unread.identity = PageReadStatus.HOLD, None
    unread.reasons = [hold("symbol_missing", "unreadable", "page_qr")]
    pages = [page_read(SERIAL, 1, 0), unread, page_read("000512001", 3, 2)]

    batch = assemble_batch(pages, registry(), TEST_BATCH)

    assert batch.status == AssemblyStatus.HOLD
    assert [(p.source_index, codes(p.reasons)) for p in batch.held_pages] == [
        (1, ["symbol_missing"]),
        (2, ["unknown_booklet"]),
    ]
    assert codes(batch.reasons) == ["unresolved_pages"]
    assert batch.booklets[0].missing_pages == [2, 3, 4]


def test_empty_batch_is_not_complete():
    assert assemble_batch([], registry(), TEST_BATCH).status == AssemblyStatus.HOLD
