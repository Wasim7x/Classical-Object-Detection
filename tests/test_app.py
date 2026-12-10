from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app import annotated_download_name, create_app
from config.settings import SETTINGS
from tests.helpers import encode

BOUNDARY = "test-boundary"


@pytest.fixture
def client():
    return TestClient(create_app())


def upload(client, data: bytes, filename: str):
    return client.post("/api/detect", files={"image": (filename, data)})


def multipart_body(filename: str, data: bytes) -> bytes:
    """Build a raw multipart body, as a browser sends it, for cases ``files=`` cannot express."""
    return (
        f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="image"; filename="{filename}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode() + data + f"\r\n--{BOUNDARY}--\r\n".encode()


def test_index_page_renders(client):
    response = client.get("/")
    assert response.status_code == 200
    page = response.text
    assert "Apple &amp; Orange Detector" in page
    assert 'data-detect-url="/api/detect"' in page
    assert 'href="/static/css/style.css"' in page


@pytest.mark.parametrize("path", ["/static/css/style.css", "/static/js/script.js"])
def test_static_assets_are_served(client, path):
    assert client.get(path).status_code == 200


def test_detect_returns_results_for_valid_image(client, fruit_scene):
    response = upload(client, encode(fruit_scene, ".jpg"), "fruit scene.jpg")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["summary"] == {"total": 5, "apple": 3, "orange": 2, "unknown": 0}
    assert len(data["detections"]) == 5
    assert data["images"]["annotated"].startswith("data:image/jpeg;base64,")
    assert data["images"]["mask"].startswith("data:image/png;base64,")
    assert data["download_name"] == "fruit_scene_annotated.jpg"


def test_detect_without_file_returns_400(client):
    response = client.post("/api/detect")
    assert response.status_code == 400
    assert response.json() == {"success": False, "error": "No image file was uploaded."}


def test_detect_with_unselected_file_returns_400(client):
    # Browsers send a file part with an empty filename when no file was chosen.
    response = client.post(
        "/api/detect",
        content=multipart_body("", b""),
        headers={"content-type": f"multipart/form-data; boundary={BOUNDARY}"},
    )
    assert response.status_code == 400
    assert response.json() == {"success": False, "error": "No image file was uploaded."}


def test_detect_rejects_unsupported_format(client, fruit_scene):
    response = upload(client, encode(fruit_scene, ".png"), "scene.gif")
    assert response.status_code == 400
    assert "Unsupported file format" in response.json()["error"]


def test_detect_rejects_corrupted_image(client):
    response = upload(client, b"\x89PNG\r\n\x1a\n" + b"\x00" * 50, "broken.png")
    assert response.status_code == 400
    assert response.json()["success"] is False


def test_detect_rejects_empty_file(client):
    response = upload(client, b"", "empty.png")
    assert response.status_code == 400
    assert "empty" in response.json()["error"]


@pytest.fixture
def small_limit_client():
    settings = replace(SETTINGS, loading=replace(SETTINGS.loading, max_file_size_mb=0.01))
    return TestClient(create_app(settings))


def test_detect_rejects_oversized_upload(small_limit_client):
    response = upload(small_limit_client, b"\xff\xd8\xff" + b"\x00" * 200_000, "big.jpg")
    assert response.status_code == 413
    assert response.json() == {
        "success": False,
        "error": "The file is larger than the 0.01 MB limit.",
    }


def test_detect_rejects_oversized_chunked_upload(small_limit_client):
    # A generator body is sent without Content-Length, so the size is checked while streaming.
    body = multipart_body("big.jpg", b"\xff\xd8\xff" + b"\x00" * 200_000)
    chunks = (body[i : i + 8192] for i in range(0, len(body), 8192))
    response = small_limit_client.post(
        "/api/detect",
        content=chunks,
        headers={"content-type": f"multipart/form-data; boundary={BOUNDARY}"},
    )
    assert response.status_code == 413
    assert "limit" in response.json()["error"]


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("fruit scene.jpg", "fruit_scene_annotated.jpg"),
        ("C:\\fakepath\\pomme é.png", "pomme_e_annotated.jpg"),
        ("../../etc/passwd.jpg", "passwd_annotated.jpg"),
        ("سیب.jpg", "image_annotated.jpg"),
    ],
)
def test_annotated_download_name_is_safe(filename, expected):
    assert annotated_download_name(filename) == expected
