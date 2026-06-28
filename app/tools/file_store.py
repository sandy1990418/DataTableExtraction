"""Temporary downloadable artifact storage."""

from __future__ import annotations

import re
import time
import uuid
from pathlib import Path
from urllib.parse import quote

STORE_DIR = Path("/tmp/backend-table-artifacts")
_store: dict[str, tuple[Path, str, str, float]] = {}


def safe_download_filename(filename: str, default: str = "artifact") -> str:
    clean = re.sub(r"[\\/\r\n\t]+", " ", filename).strip()
    clean = re.sub(r"\s+", " ", clean)
    return clean or default


def ascii_fallback_filename(filename: str, default: str = "artifact") -> str:
    clean = safe_download_filename(filename, default=default)
    ascii_name = re.sub(r"[^A-Za-z0-9._ -]+", "", clean).strip(" .")
    return ascii_name or default


def content_disposition(filename: str) -> str:
    safe_name = safe_download_filename(filename)
    fallback = ascii_fallback_filename(safe_name)
    return f'attachment; filename="{fallback}"; filename*=UTF-8\'\'{quote(safe_name)}'


def store_file(data: bytes, filename: str, media_type: str, ttl_seconds: int) -> str:
    token = uuid.uuid4().hex
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    path = STORE_DIR / f"{token}{Path(filename).suffix}"
    path.write_bytes(data)
    _store[token] = (path, safe_download_filename(filename), media_type, time.monotonic() + ttl_seconds)
    return token


def get_file_entry(token: str) -> tuple[bytes, str, str] | None:
    entry = _store.get(token)
    if entry is None:
        return None
    path, filename, media_type, expiry = entry
    if time.monotonic() > expiry or not path.exists():
        _store.pop(token, None)
        path.unlink(missing_ok=True)
        return None
    return path.read_bytes(), filename, media_type


def evict_expired() -> None:
    now = time.monotonic()
    expired = [token for token, entry in _store.items() if now > entry[3]]
    for token in expired:
        path, _, _, _ = _store.pop(token)
        path.unlink(missing_ok=True)
