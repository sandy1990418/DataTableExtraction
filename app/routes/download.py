from __future__ import annotations

import io
import re

from fastapi import APIRouter
from fastapi.responses import JSONResponse, StreamingResponse

from app.tools.file_store import content_disposition, get_file_entry

router = APIRouter()

_TOKEN_RE = re.compile(r"^[0-9a-f]{32}$")


@router.get("/download/{token}", summary="Download a previously generated artifact")
async def download(token: str):
    if not _TOKEN_RE.match(token):
        return JSONResponse(status_code=400, content={"error": "Invalid token."})

    entry = get_file_entry(token)
    if entry is None:
        return JSONResponse(status_code=404, content={"error": "File not found or expired."})
    data, filename, media_type = entry

    return StreamingResponse(
        io.BytesIO(data),
        media_type=media_type,
        headers={"Content-Disposition": content_disposition(filename)},
    )
