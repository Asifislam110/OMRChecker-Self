import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("zxingcpp")

from src.reliable_omr.booklet import BookletPageReader, PageReadStatus  # noqa: E402
from src.reliable_omr.booklet.layout import CORNERS  # noqa: E402
from src.tests.booklet_pages import SERIAL, render_page  # noqa: E402


@pytest.fixture(scope="module")
def reader():
    return BookletPageReader()


def turned(page, quarter_turns_clockwise):
    return np.ascontiguousarray(np.rot90(page, k=-quarter_turns_clockwise))


def skewed(page, degrees, shift=(0, 0)):
    height, width = page.shape
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), degrees, 1.0)
    matrix[:, 2] += shift
    return cv2.warpAffine(page, matrix, (width, height), borderValue=255)


def blank(page, region, layout, page_number=1, margin=6):
    """Paint over a header area, following the artwork shift of even pages."""

    shift = 0 if page_number % 2 else -int(round(layout.even_side_shift_pt * layout.px_per_pt))
    out = page.copy()
    out[
        region.y - margin : region.y + region.height + margin,
        region.x + shift - margin : region.x + shift + region.width + margin,
    ] = 255
    return out


def reason_codes(read):
    return [(reason.code, reason.scope) for reason in read.reasons if reason.severity == "error"]


def assert_held(read, *expected):
    assert read.status == PageReadStatus.HOLD
    assert read.identity is None
    assert reason_codes(read) == list(expected)


@pytest.mark.parametrize("page_number, side", [(1, "odd"), (2, "even"), (34, "even")])
def test_clean_page_is_read_from_its_own_codes(reader, page_number, side):
    read = reader.read_page(render_page(reader.layout, page_number), source_index=7)

    assert read.status == PageReadStatus.READ and read.reasons == []
    assert read.identity.booklet_serial == SERIAL
    assert read.identity.page_number == page_number
    assert read.identity.page_token == "{}{:02d}".format(SERIAL, page_number)
    assert (read.side, read.registration.physical_side_hint) == (side, side)
    assert read.registration.rotation_degrees == 0
    assert [symbol.text for symbol in read.symbols] == [
        "OSM1|P|{}|{:02d}".format(SERIAL, page_number),
        "{}{:02d}".format(SERIAL, page_number),
        "OSM1|B|{}".format(SERIAL),
    ]
    assert [label.text for label in read.labels] == ["{:02d}".format(page_number), SERIAL]
    if page_number == 1:
        assert [symbol.text for symbol in read.extra_symbols] == ["OSM1|B|{}".format(SERIAL)]
    else:
        assert read.extra_symbols == []
    assert max(symbol.centre_error_pt for symbol in read.symbols) < 1.0
    assert read.source_index == 7


def test_leading_zeros_survive_the_round_trip(reader):
    read = reader.read_page(render_page(reader.layout, 3, serial="000000042"))

    assert read.identity.booklet_serial == "000000042"
    assert read.identity.page_token == "00000004203"
    assert read.to_dict()["identity"]["booklet_serial"] == "000000042"


@pytest.mark.parametrize("page_number", [5, 6])
@pytest.mark.parametrize("quarter_turns", [1, 2, 3])
def test_rotated_scan_reports_its_rotation(reader, page_number, quarter_turns):
    read = reader.read_page(turned(render_page(reader.layout, page_number), quarter_turns))

    assert read.status == PageReadStatus.READ
    assert read.identity.page_number == page_number
    assert read.registration.rotation_degrees == quarter_turns * 90


@pytest.mark.parametrize("degrees, shift", [(2.0, (0, 0)), (-2.0, (25, -18)), (0.0, (-30, 22))])
def test_skewed_and_shifted_scan_is_registered(reader, degrees, shift):
    read = reader.read_page(skewed(render_page(reader.layout, 9), degrees, shift))

    assert read.status == PageReadStatus.READ
    assert read.identity.page_number == 9
    assert max(symbol.centre_error_pt for symbol in read.symbols) < 1.0


def test_upside_down_skewed_scan(reader):
    read = reader.read_page(skewed(turned(render_page(reader.layout, 12), 2), 1.5))

    assert read.identity.page_number == 12
    assert read.registration.rotation_degrees == 180


def test_header_codes_read_from_the_registered_crop_when_the_page_pass_misses(reader, monkeypatch):
    from src.reliable_omr.booklet import codes

    page = render_page(reader.layout, 4)
    real = codes.read_symbols
    calls = []

    def miss_whole_page_pass(image):
        calls.append(image.shape)
        return [] if len(calls) == 1 else real(image)

    monkeypatch.setattr(codes, "read_symbols", miss_whole_page_pass)

    read = reader.read_page(page)

    assert read.status == PageReadStatus.READ and read.identity.page_number == 4
    assert {symbol.attempt for symbol in read.symbols} == {"crop"}


@pytest.mark.parametrize("corner", CORNERS)
def test_missing_cross_holds_the_page(reader, corner):
    page = render_page(reader.layout, 1)
    x, y = reader.layout.cross_centres_px("odd")[CORNERS.index(corner)].round().astype(int)
    page[y - 45 : y + 45, x - 45 : x + 45] = 255

    read = reader.read_page(page)

    assert_held(read, ("cross_missing", corner))
    # The codes are still reported as evidence for a reviewer.
    assert len(read.other_symbols) == 4  # three header codes and the cover QR


def test_clipped_scan_holds_the_page(reader):
    page = render_page(reader.layout, 1)[:, 260:]

    assert reason_codes(reader.read_page(page))[0][0] in {"cross_missing", "cross_geometry_invalid"}
    assert reader.read_page(page).identity is None


def test_stretched_scan_is_not_accepted_as_aligned(reader):
    page = render_page(reader.layout, 1)
    stretched = cv2.resize(page, None, fx=1.0, fy=0.93, interpolation=cv2.INTER_AREA)

    assert_held(reader.read_page(stretched), ("cross_geometry_invalid", "page"))


def test_blank_page_holds(reader):
    page = np.full(reader.layout.canonical_size_px[::-1], 255, dtype=np.uint8)

    read = reader.read_page(page)

    assert read.status == PageReadStatus.HOLD
    assert {code for code, _ in reason_codes(read)} == {"cross_missing"}


def test_page_without_header_codes_has_no_known_rotation(reader):
    page = render_page(reader.layout, 1, page_qr="", page_token="", booklet_qr="")

    assert_held(reader.read_page(page), ("orientation_unresolved", "page"))


@pytest.mark.parametrize("role", ["page_qr", "page_token", "booklet_qr"])
def test_unreadable_code_holds_the_page(reader, role):
    read = reader.read_page(render_page(reader.layout, 1, **{role: ""}))

    assert_held(read, ("symbol_missing", role))
    assert [s.decoded for s in read.symbols].count(True) == 2


@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({"page_qr": "OSM1|P|000900101|02"}, ("code_conflict", "page")),
        ({"page_token": "00090010201"}, ("code_conflict", "page")),
        ({"booklet_qr": "OSM1|B|000900102"}, ("code_conflict", "page")),
        ({"page_qr": "P2|512001|01"}, ("symbol_not_osm1", "page_qr")),
        ({"booklet_qr": "B2|512001"}, ("symbol_not_osm1", "booklet_qr")),
        ({"page_label": "07"}, ("label_mismatch", "page_label")),
        ({"booklet_label": "000900107"}, ("label_mismatch", "booklet_label")),
    ],
)
def test_conflicting_header_holds_the_page(reader, overrides, expected):
    read = reader.read_page(render_page(reader.layout, 1, **overrides))

    assert_held(read, expected)
    # What was actually printed stays visible to the reviewer.
    assert all(symbol.decoded for symbol in read.symbols)


@pytest.mark.parametrize("page_number", [1, 2])
@pytest.mark.parametrize("role", ["page_label", "booklet_label"])
def test_unreadable_label_holds_the_page(reader, page_number, role):
    page = render_page(reader.layout, page_number)
    region = next(r for r, _ in reader.layout.label_regions() if r.role == role)

    read = reader.read_page(blank(page, region, reader.layout, page_number, margin=0))

    assert_held(read, ("label_unverified", role))


def test_code_moved_from_its_printed_place_is_not_used(reader):
    layout = reader.layout
    page = render_page(layout, 1)
    region = next(r for r, _ in layout.symbol_regions() if r.role == "booklet_qr")
    patch = page[region.y : region.y + region.height, region.x : region.x + region.width].copy()
    moved = blank(page, region, layout)
    moved[region.y + 400 : region.y + 400 + region.height, region.x : region.x + region.width] = patch

    read = reader.read_page(moved)

    assert_held(read, ("symbol_missing", "booklet_qr"))
    assert [symbol.text for symbol in read.other_symbols] == ["OSM1|B|000900101"]


def test_cover_without_its_extra_qr_is_held(reader):
    page = render_page(reader.layout, 1)
    region = reader.layout.cover_symbol_regions()[0][0]
    page[region.y - 4 : region.y + region.height + 4, region.x - 4 : region.x + region.width + 4] = 255

    assert_held(reader.read_page(page), ("symbol_missing", "cover_qr"))


def test_source_index_is_not_used_as_page_number(reader):
    read = reader.read_page(render_page(reader.layout, 20), source_index=0)

    assert read.identity.page_number == 20


def test_pdf_input_is_read_page_by_page(reader):
    pymupdf = pytest.importorskip("pymupdf")
    layout = reader.layout
    document = pymupdf.open()
    for number in (2, 1):
        ok, png = cv2.imencode(".png", render_page(layout, number))
        assert ok
        page = document.new_page(width=layout.width_pt, height=layout.height_pt)
        page.insert_image(page.rect, stream=png.tobytes())

    reads = reader.read_document(document.tobytes())

    assert [(r.source_index, r.identity.page_number) for r in reads] == [(0, 2), (1, 1)]
