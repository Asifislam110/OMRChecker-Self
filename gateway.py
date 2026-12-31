"""Private ASGI boundary. No dependence on SQL or shared customer storage."""
import asyncio
import json
import os
from pathlib import Path
import secrets
import time

from starlette.responses import JSONResponse

def secret(name, required=True):
    path = os.getenv(name + "_FILE")
    value = Path(path).read_text().strip() if path else os.getenv(name, "").strip()
    if not required and not value:
        return ""
    if len(value) < 32 or not value.isascii() or not value.isprintable():
        raise RuntimeError("Missing or invalid service credential: " + name)
    os.environ[name] = value
    return value.encode()

key = secret("OMR_API_KEY")
reader = secret("OSM_READER_API_KEY", False)
if reader and secrets.compare_digest(reader, key):
    raise RuntimeError("Separate credentials required")
from src.reliable_omr.service import app as engine
from src.reliable_omr.opencv import cv2
if cv2 is not None:
    cv2.setNumThreads(1)
slots = asyncio.Semaphore(1)

async def app(scope, receive, send):
    if scope["type"] != "http":
        return await engine(scope, receive, send)
    path = scope["path"]
    status = 500
    start = time.monotonic()
    async def reply(code, reason):
        await JSONResponse({"detail": reason}, status_code=code)(scope, receive, send)
    if path == "/health" and scope["method"] == "GET":
        return await engine(scope, receive, send)
    expected = {"/process": key, "/osm/read": reader}.get(path)
    if not expected or scope["method"] != "POST":
        return await reply(404, "not found")
    headers = dict(scope["headers"])
    if not secrets.compare_digest(headers.get(b"x-api-key", b""), expected):
        return await reply(401, "invalid or missing API key")
    limit = (204 if path == "/osm/read" else 32) * 1024 * 1024
    length = headers.get(b"content-length", b"")
    if not length.isdigit() or len(length) > 10:
        return await reply(411, "content length required")
    if int(length) > limit:
        return await reply(413, "request too large")
    if slots.locked():
        return await reply(503, "reader busy")
    async def observed(event):
        nonlocal status
        if event["type"] == "http.response.start":
            status = event["status"]
        await send(event)
    async with slots:
        try:
            await engine(scope, receive, observed)
        except Exception:
            # Starlette has already sent a generic 500. Do not log exception text or payloads.
            print(json.dumps({"event":"reader_failure","route":path}),flush=True)
        finally:
            print(json.dumps({"event":"scan","route":path,"status":status,
                              "ms":round((time.monotonic()-start)*1000)}),flush=True)
