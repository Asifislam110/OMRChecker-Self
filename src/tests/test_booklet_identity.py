import pytest

from src.reliable_omr.booklet.contracts import LabelRead, SymbolRead
from src.reliable_omr.booklet.identity import (
    parse_booklet_qr,
    parse_page_qr,
    parse_page_token,
    resolve_page_identity,
)


def symbol(role, text):
    return SymbolRead(
        role=role,
        expected_symbology="QRCode",
        decoded=text is not None,
        text=text,
        raw_hex=None,
        symbology=None,
        region_px=[0, 0, 1, 1],
        centre_px=None,
        centre_error_pt=None,
        attempt=None,
    )


def label(role, text):
    return LabelRead(
        role=role,
        read=text is not None,
        text=text,
        expected_digits=len(text or ""),
        glyph_scores=[],
        glyph_margins=[],
        region_px=[0, 0, 1, 1],
    )


def page(
    page_qr="OSM1|P|000900101|03",
    token="00090010103",
    booklet_qr="OSM1|B|000900101",
    page_label="03",
    booklet_label="000900101",
    cover_qr=False,
):
    extra = None if cover_qr is False else [symbol("cover_qr", cover_qr)]
    return resolve_page_identity(
        [
            symbol("page_qr", page_qr),
            symbol("page_token", token),
            symbol("booklet_qr", booklet_qr),
        ],
        [label("page_label", page_label), label("booklet_label", booklet_label)],
        extra,
    )


def codes(reasons):
    return [(reason.code, reason.scope) for reason in reasons]


def test_leading_zeros_are_kept_as_text():
    assert parse_page_qr("OSM1|P|000000007|01") == ("000000007", "01")
    assert parse_page_token("00000000701") == ("000000007", "01")
    assert parse_booklet_qr("OSM1|B|000000007") == "000000007"


@pytest.mark.parametrize(
    "text",
    [
        "P2|512001|03",  # static sample artwork
        "OSM1|P|900101|03",  # leading zeros dropped
        "OSM1|P|000900101|3",
        "OSM1|P|000900101|03 ",
        " OSM1|P|000900101|03",
        "osm1|p|000900101|03",
        "OSM2|P|000900101|03",
        "OSM1|B|000900101",
        "OSM1|P|000900101|03\n",
        "OSM1|P|00090010\u0661|03",  # a digit from another script
    ],
)
def test_page_qr_must_match_the_contract_exactly(text):
    assert parse_page_qr(text) is None


@pytest.mark.parametrize("text", ["0009001013", "000900101033", "0009001010A", "B2|512001"])
def test_other_codes_must_match_the_contract_exactly(text):
    assert parse_page_token(text) is None
    assert parse_booklet_qr(text) is None


def test_agreeing_codes_and_labels_give_an_identity():
    identity, reasons = page()
    matching, cover_reasons = page(
        page_qr="OSM1|P|000900101|01",
        token="00090010101",
        page_label="01",
        cover_qr="OSM1|B|000900101",
    )

    assert matching is not None and cover_reasons == []

    assert reasons == []
    assert (identity.booklet_serial, identity.page_number, identity.page_token) == (
        "000900101",
        3,
        "00090010103",
    )


@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({"page_qr": None}, [("symbol_missing", "page_qr")]),
        ({"token": None}, [("symbol_missing", "page_token")]),
        ({"booklet_qr": None}, [("symbol_missing", "booklet_qr")]),
        ({"page_qr": "P2|512001|03"}, [("symbol_not_osm1", "page_qr")]),
        ({"booklet_qr": "B2|512001"}, [("symbol_not_osm1", "booklet_qr")]),
        ({"page_qr": "OSM1|P|000900101|04"}, [("code_conflict", "page")]),
        ({"token": "00090010203"}, [("code_conflict", "page")]),
        ({"booklet_qr": "OSM1|B|000900102"}, [("code_conflict", "page")]),
        (
            {"page_qr": "OSM1|P|000900101|00", "token": "00090010100", "page_label": "00"},
            [("page_out_of_range", "page")],
        ),
        ({"page_label": None}, [("label_unverified", "page_label")]),
        ({"booklet_label": None}, [("label_unverified", "booklet_label")]),
        ({"page_label": "08"}, [("label_mismatch", "page_label")]),
        ({"booklet_label": "000900107"}, [("label_mismatch", "booklet_label")]),
        ({"cover_qr": None}, [("symbol_missing", "cover_qr")]),
        ({"cover_qr": "B2|512001"}, [("symbol_not_osm1", "cover_qr")]),
        ({"cover_qr": "OSM1|B|000900102"}, [("code_conflict", "cover_qr")]),
    ],
)
def test_any_disagreement_withholds_the_identity(overrides, expected):
    identity, reasons = page(**overrides)

    assert identity is None
    assert codes(reasons) == expected
    assert all(reason.severity == "error" for reason in reasons)
