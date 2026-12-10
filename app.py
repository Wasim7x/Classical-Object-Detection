"""FastAPI web interface: page routes and the detection API."""

from __future__ import annotations

import base64
import logging
import re
import unicodedata
from pathlib import PurePosixPath

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from config.settings import PROJECT_ROOT, SETTINGS, Settings
from src.detection import detect_objects
from src.image_loader import ImageLoadError, load_image_from_bytes
from src.visualization import create_mask_visualization, draw_detections, encode_image

logger = logging.getLogger(__name__)

_MULTIPART_OVERHEAD_BYTES = 64 * 1024
_UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9_.-]+")


def to_data_url(image_bytes: bytes, mime_type: str) -> str:
    """Embed encoded image bytes in a data URL the browser can display directly."""
    return f"data:{mime_type};base64,{base64.b64encode(image_bytes).decode('ascii')}"


def error_response(message: str, status: int) -> JSONResponse:
    return JSONResponse({"success": False, "error": message}, status_code=status)


def annotated_download_name(filename: str) -> str:
    """Build a safe ASCII download name such as ``fruit_scene_annotated.jpg``."""
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    stem = unicodedata.normalize("NFKD", PurePosixPath(name).stem)
    stem = stem.encode("ascii", "ignore").decode("ascii")
    stem = _UNSAFE_FILENAME_CHARS.sub("_", stem).strip("._")
    return f"{stem or 'image'}_annotated.jpg"


class BodySizeLimitMiddleware:
    """Reject request bodies larger than ``max_bytes`` with HTTP 413.

    Declared sizes (Content-Length) are rejected before anything is read. Bodies
    without one (chunked uploads) are counted while they stream in, so an
    oversized upload is never fully buffered.
    """

    def __init__(self, app: ASGIApp, max_bytes: int, message: str) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.message = message

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        content_length = Headers(scope=scope).get("content-length", "")
        if content_length.isdigit() and int(content_length) > self.max_bytes:
            await error_response(self.message, 413)(scope, receive, send)
            return

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    # FastAPI re-raises HTTPException from body parsing, so this
                    # reaches the handler below instead of becoming a generic 400.
                    raise HTTPException(status_code=413, detail=self.message)
            return message

        await self.app(scope, limited_receive, send)


def create_app(settings: Settings = SETTINGS) -> FastAPI:
    """Create the FastAPI application."""
    app = FastAPI(title="Apple & Orange Detector")
    max_upload_bytes = int(settings.loading.max_file_size_mb * 1024 * 1024)
    max_upload_mb = f"{settings.loading.max_file_size_mb:g}"

    app.add_middleware(
        BodySizeLimitMiddleware,
        max_bytes=max_upload_bytes + _MULTIPART_OVERHEAD_BYTES,
        message=f"The file is larger than the {max_upload_mb} MB limit.",
    )
    app.mount("/static", StaticFiles(directory=PROJECT_ROOT / "static"), name="static")
    templates = Jinja2Templates(directory=PROJECT_ROOT / "templates")
    templates.env.globals["url_path_for"] = app.url_path_for

    @app.exception_handler(HTTPException)
    async def http_error(_request: Request, error: HTTPException) -> JSONResponse:
        response = error_response(str(error.detail), error.status_code)
        response.headers.update(error.headers or {})
        return response

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index(request: Request):
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "allowed_extensions": ",".join(settings.loading.allowed_extensions),
                "max_upload_bytes": max_upload_bytes,
                "max_upload_mb": max_upload_mb,
            },
        )

    # A plain ``def`` endpoint runs in FastAPI's thread pool, so the CPU-bound
    # OpenCV work does not block the event loop.
    @app.post("/api/detect")
    def detect(image: UploadFile | None = File(None)):
        if image is None or not image.filename:
            return error_response("No image file was uploaded.", 400)
        try:
            frame = load_image_from_bytes(image.file.read(), image.filename, settings.loading)
        except ImageLoadError as error:
            return error_response(str(error), 400)

        try:
            result = detect_objects(frame, settings)
            annotated = draw_detections(frame, result.detections, settings.visualization)
            mask_view = create_mask_visualization(
                result.segmentation, result.detections, settings.visualization
            )
            annotated_jpeg = encode_image(annotated, ".jpg", settings.visualization.jpeg_quality)
            mask_png = encode_image(mask_view, ".png")
        except Exception:
            logger.exception("Detection failed for %s", image.filename)
            return error_response("Detection failed because of an internal error.", 500)

        payload = result.to_dict()
        payload["success"] = True
        payload["download_name"] = annotated_download_name(image.filename)
        payload["images"] = {
            "annotated": to_data_url(annotated_jpeg, "image/jpeg"),
            "mask": to_data_url(mask_png, "image/png"),
        }
        return payload

    return app
