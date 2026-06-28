"""Downloadable artifact export for grounded data tables."""

from __future__ import annotations

import csv
import io
import logging
from typing import Literal

from app.config import Settings
from app.models.data_table import GroundedDataTable
from app.services.data_table.exporters import to_pptx_table, to_simple_table
from app.tools.file_store import evict_expired, store_file
from app.tools.table_pptx import build_tables_pptx, safe_pptx_filename

logger = logging.getLogger(__name__)

ExportFormat = Literal["csv", "pptx"]

CSV_MIME = "text/csv; charset=utf-8"
PPTX_MIME = "application/vnd.openxmlformats-officedocument.presentationml.presentation"


def _download_descriptor(token: str, filename: str, media_type: str, fmt: ExportFormat) -> dict:
    return {
        "type": "download",
        "format": fmt,
        "url": f"/download/{token}",
        "filename": filename,
        "media_type": media_type,
    }


def _csv_filename(title: str) -> str:
    clean = safe_pptx_filename(f"{title}.pptx").removesuffix(".pptx")
    return f"{clean or 'table'}.csv"


def build_table_csv_bytes(data_table: GroundedDataTable) -> bytes:
    simple = to_simple_table(data_table)
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(simple["headers"])
    writer.writerows(simple["rows"])
    return buffer.getvalue().encode("utf-8-sig")


def export_data_table_artifacts(
    data_table: GroundedDataTable,
    formats: list[ExportFormat],
    settings: Settings,
) -> dict[str, dict]:
    """Create requested downloadable artifacts and return descriptors by format."""
    artifacts: dict[str, dict] = {}
    requested = list(dict.fromkeys(formats))
    if not requested:
        return artifacts

    evict_expired()
    title = data_table.schema_.title.strip() or "Data Table"

    if "csv" in requested:
        filename = _csv_filename(title)
        data = build_table_csv_bytes(data_table)
        token = store_file(data, filename, CSV_MIME, settings.DOWNLOAD_TTL_SECONDS)
        artifacts["csv"] = _download_descriptor(token, filename, CSV_MIME, "csv")

    if "pptx" in requested:
        pptx_table = to_pptx_table(data_table)
        filename = safe_pptx_filename(f"{title}.pptx")
        try:
            data = build_tables_pptx([pptx_table])
        except Exception as exc:
            logger.error("build_tables_pptx failed: %s", exc, exc_info=True)
            artifacts["pptx"] = {
                "type": "error",
                "format": "pptx",
                "message": f"PPTX generation failed: {exc}",
            }
        else:
            token = store_file(data, filename, PPTX_MIME, settings.DOWNLOAD_TTL_SECONDS)
            artifacts["pptx"] = _download_descriptor(token, filename, PPTX_MIME, "pptx")

    return artifacts
