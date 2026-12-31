import hashlib

import pytest
from fastapi.testclient import TestClient

from src.reliable_omr.service import create_app

KEY = "private-reader-test"
HEADERS = {"X-Api-Key": KEY}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("OSM_READER_API_KEY", KEY)
    with TestClient(create_app()) as api:
        yield api


def test_booklet_route_is_off_by_default(monkeypatch):
    monkeypatch.delenv("OSM_READER_API_KEY", raising=False)
    with TestClient(create_app()) as api:
        assert api.post("/osm/read").status_code == 404


def test_booklet_reader_requires_a_separate_key(client):
    files = {"file": ("scan.pdf", b"%PDF-1.7")}
    assert client.post("/osm/read", files=files).status_code == 401


@pytest.mark.parametrize("data,status", [(b"%PDF-broken", 422), (b"not a scan", 415)])
def test_invalid_booklet_is_not_evidence(client, data, status):
    response = client.post("/osm/read", files={"file": ("x", data)}, headers=HEADERS)
    assert response.status_code == status


def test_booklet_reads_original_bytes_not_supplied_observations(client):
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("zxingcpp")
    from src.reliable_omr.booklet import BookletPageReader
    from src.tests.booklet_pages import SERIAL, render_page

    image = render_page(BookletPageReader().layout, 1)
    data = cv2.imencode(".png", image)[1].tobytes()
    response = client.post(
        "/osm/read", files={"file": ("scan.png", data)}, headers=HEADERS,
        data={"observations": '[{"status":"hold"}]'},
    )
    assert response.status_code == 200
    result = response.json()
    assert result["sha256"] == hashlib.sha256(data).hexdigest()
    assert result["page_count"] == len(result["pages"]) == 1
    assert result["pages"][0]["identity"]["booklet_serial"] == SERIAL
    assert result["pages"][0]["source_index"] == 0
