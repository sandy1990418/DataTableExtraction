"""POST /data-table — NotebookLM-style grounded data table generation."""

from __future__ import annotations

import asyncio
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.models.schemas import DocumentInput
from app.services.data_table.artifact_exporter import export_data_table_artifacts
from app.services.data_table.exporters import (
    to_citation_table,
    to_debug_json,
    to_simple_table,
)
from app.services.data_table.deepagent_table_agent import generate_data_table_from_documents

router = APIRouter()

ExportFormat = Literal["csv", "pptx"]


class DataTableRequest(BaseModel):
    documents: list[DocumentInput] = Field(description="One or more markdown documents")
    hint: str = Field(default="", description="What kind of table the user wants")
    analyze_images: bool = Field(default=True)
    max_rows: int = Field(default=20, ge=1, le=100)
    max_columns: int = Field(default=6, ge=3, le=12)
    output_formats: list[ExportFormat] = Field(
        default_factory=lambda: ["pptx"],
        description="Download artifact formats to create.",
    )


@router.post("/data-table", summary="Documents + hint → NotebookLM-style grounded data table")
async def data_table_endpoint(body: DataTableRequest, settings: Settings = Depends(get_settings)):
    try:
        data_table = await generate_data_table_from_documents(
            documents=body.documents,
            hint=body.hint,
            settings=settings,
            analyze_images=body.analyze_images,
            max_rows=body.max_rows,
            max_columns=body.max_columns,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    simple = to_simple_table(data_table)
    citations = to_citation_table(data_table)
    debug = to_debug_json(data_table)
    artifacts = await asyncio.to_thread(
        export_data_table_artifacts,
        data_table,
        body.output_formats,
        settings,
    )

    payload = {
        "type": "data_table",
        "table": simple,
        "citations": citations,
        "grounded_table": debug,
        "metrics": data_table.metrics,
        "debug_trace": data_table.debug_trace,
        "warnings": data_table.warnings,
        "artifacts": artifacts,
    }
    # Backward-compatible shortcuts for existing clients.
    if "pptx" in artifacts:
        payload["pptx"] = artifacts["pptx"]
    if "csv" in artifacts:
        payload["csv"] = artifacts["csv"]
    return payload
