"""Intent-level critique for drafted tables.

The deterministic verifier checks citations and evidence mechanics.  This module
checks a different question: does the drafted table actually answer the user's
request in a useful shape?
"""

from __future__ import annotations

import json
import logging
from typing import Literal

from pydantic import BaseModel

from app.config import Settings
from app.models.data_table import EvidenceBlock
from app.services.data_table.column_policy import is_user_facing_column_name
from app.services.data_table.llm_client import make_client
from app.services.data_table.source_table_summary import SourceTableSummary
from app.services.data_table.table_composer import DraftDataTable
from app.services.data_table.table_curator import CuratedTableBrief, render_curated_brief
from app.services.data_table.table_planner import DataTablePlan, PlannedColumn

logger = logging.getLogger(__name__)

PurposeType = Literal[
    "concept_summary",
    "result_summary",
    "raw_metric_extraction",
    "source_table_reconstruction",
    "system_comparison",
]
TableFormat = Literal["wide", "long"]
ValueType = Literal["string", "number", "boolean", "date", "list", "unknown"]
EvidencePolicy = Literal["source_table", "text", "mixed"]

_PURPOSE_TYPES = {
    "concept_summary",
    "result_summary",
    "raw_metric_extraction",
    "source_table_reconstruction",
    "system_comparison",
}
_TABLE_FORMATS = {"wide", "long"}
_VALUE_TYPES = {"string", "number", "boolean", "date", "list", "unknown"}
_EVIDENCE_POLICIES = {"source_table", "text", "mixed"}


class SuggestedColumn(BaseModel):
    name: str
    description: str = ""
    value_type: ValueType = "string"
    evidence_policy: EvidencePolicy = "mixed"


class IntentFitReview(BaseModel):
    ok: bool = True
    issues: list[str] = []
    repair_instructions: list[str] = []
    suggested_purpose_type: PurposeType | None = None
    suggested_row_grain: str = ""
    suggested_table_format: TableFormat | None = None
    suggested_columns: list[SuggestedColumn] = []
    suggested_candidate_rows: list[str] = []
    reason: str = ""


FIT_CRITIC_SYSTEM = """\
You are an intent-fit critic for grounded data tables.
Do not fact-check citations. Judge whether the drafted table shape and content
answer the user's request.

Mark ok=false when:
- The table uses the wrong row grain for the user's goal.
- Important dimensions from the request are missing as columns.
- The table is mostly a raw extraction when the user asked for synthesis.
- The table is a generic benchmark summary when the user asked for architecture,
  mechanism, concept, comparison, or decision support.
- Candidate rows omit obvious primary subjects visible in the evidence.

When ok=false, return actionable suggestions that can be used to regenerate the
table. Keep suggested columns to 3-8 useful columns.
Suggested columns must be user-facing. Do NOT suggest evidence_strength,
confidence, citation, source id, status, support level, verification, or other
internal/debug columns. Evidence/citations are exported separately.

Return compact JSON only:
{
  "ok": true,
  "issues": ["..."],
  "repair_instructions": ["..."],
  "suggested_purpose_type": "concept_summary | result_summary | raw_metric_extraction | source_table_reconstruction | system_comparison | null",
  "suggested_row_grain": "...",
  "suggested_table_format": "wide | long | null",
  "suggested_columns": [{"name": "...", "description": "...", "value_type": "string|number|boolean|date|list|unknown", "evidence_policy": "source_table|text|mixed"}],
  "suggested_candidate_rows": ["..."],
  "reason": "..."
}
"""


def _safe_list(value) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _clean_choice(value, allowed: set[str], default=None):
    if value is None:
        return default
    value = str(value).strip()
    return value if value in allowed else default


def _parse_columns(raw_columns) -> list[SuggestedColumn]:
    columns: list[SuggestedColumn] = []
    if not isinstance(raw_columns, list):
        return columns
    seen: set[str] = set()
    for raw in raw_columns:
        if isinstance(raw, str):
            raw = {"name": raw, "description": raw}
        if not isinstance(raw, dict):
            continue
        name = str(raw.get("name", "")).strip()
        if not is_user_facing_column_name(name) or name.lower() in seen:
            continue
        seen.add(name.lower())
        columns.append(
            SuggestedColumn(
                name=name,
                description=str(raw.get("description") or name).strip(),
                value_type=_clean_choice(raw.get("value_type", "string"), _VALUE_TYPES, "string"),  # type: ignore[arg-type]
                evidence_policy=_clean_choice(raw.get("evidence_policy", "mixed"), _EVIDENCE_POLICIES, "mixed"),  # type: ignore[arg-type]
            )
        )
    return columns


def parse_intent_fit_review(data: dict) -> IntentFitReview:
    return IntentFitReview(
        ok=bool(data.get("ok", True)),
        issues=_safe_list(data.get("issues", [])),
        repair_instructions=_safe_list(data.get("repair_instructions", [])),
        suggested_purpose_type=_clean_choice(data.get("suggested_purpose_type"), _PURPOSE_TYPES, None),  # type: ignore[arg-type]
        suggested_row_grain=str(data.get("suggested_row_grain", "")).strip(),
        suggested_table_format=_clean_choice(data.get("suggested_table_format"), _TABLE_FORMATS, None),  # type: ignore[arg-type]
        suggested_columns=_parse_columns(data.get("suggested_columns", [])),
        suggested_candidate_rows=_safe_list(data.get("suggested_candidate_rows", [])),
        reason=str(data.get("reason", "")).strip(),
    )


def _format_draft_table(draft: DraftDataTable, max_rows: int = 25) -> str:
    rows = []
    for row in draft.rows[:max_rows]:
        rows.append({
            "row_label": row.row_label,
            "cells": {
                col: {"value": cell.value, "status": cell.status}
                for col, cell in row.cells.items()
            },
        })
    return json.dumps({"headers": draft.headers, "rows": rows}, ensure_ascii=False)


def _format_evidence_inventory(
    evidence_store: list[EvidenceBlock],
    summaries: list[SourceTableSummary],
) -> str:
    table_lines = []
    for s in summaries[:12]:
        table_lines.append(
            f"- {s.table_id}/{s.evidence_id}: title={s.title}; headers={s.headers}; "
            f"rows={s.row_count}; labels={s.all_row_labels[:30]}"
        )
    text_lines = []
    for block in evidence_store[:30]:
        preview = (block.text or "")[:450].replace("\n", " ")
        table_note = f" table_headers={block.table_markdown.splitlines()[0][:120]}" if block.table_markdown else ""
        text_lines.append(f"- {block.evidence_id}: {block.title or ''}; {preview}{table_note}")
    return (
        "Source tables:\n" + ("\n".join(table_lines) or "(none)") +
        "\n\nEvidence previews:\n" + ("\n".join(text_lines) or "(none)")
    )


def apply_intent_review_to_plan(
    plan: DataTablePlan,
    review: IntentFitReview,
) -> tuple[DataTablePlan, bool]:
    if review.ok:
        return plan, False

    revised = plan.model_copy(deep=True)
    changed = False

    if review.suggested_purpose_type:
        revised.table_purpose_type = review.suggested_purpose_type
        changed = True
    if review.suggested_table_format:
        revised.table_format = review.suggested_table_format
        changed = True
    if review.suggested_row_grain:
        revised.row_grain = review.suggested_row_grain
        changed = True
    if len(review.suggested_columns) >= 3:
        revised.columns = [
            PlannedColumn(
                name=col.name,
                description=col.description or col.name,
                value_type=col.value_type,
                evidence_policy=col.evidence_policy,
            )
            for col in review.suggested_columns
        ]
        changed = True
    if review.suggested_candidate_rows:
        revised.candidate_rows = list(review.suggested_candidate_rows)
        changed = True

    if changed:
        reason = f"Intent-fit review applied: {review.reason or '; '.join(review.issues)}"
        revised.reason = f"{revised.reason}\n{reason}".strip() if revised.reason else reason
    return revised, changed


async def run_table_fit_review(
    hint: str,
    plan: DataTablePlan,
    draft: DraftDataTable,
    evidence_store: list[EvidenceBlock],
    source_table_summaries: list[SourceTableSummary],
    settings: Settings,
    curated_brief: CuratedTableBrief | None = None,
    debug_trace: list | None = None,
) -> IntentFitReview | None:
    if not draft.rows:
        return None

    client = make_client(settings)
    curator_section = (
        f"\n\nEditorial curator brief:\n{render_curated_brief(curated_brief)}"
        if curated_brief is not None else ""
    )
    user_msg = (
        f"User request: {hint}\n\n"
        f"Current plan:\n{json.dumps(plan.model_dump(), ensure_ascii=False)}\n"
        f"{curator_section}\n\n"
        f"Draft table:\n{_format_draft_table(draft)}\n\n"
        f"Evidence inventory:\n{_format_evidence_inventory(evidence_store, source_table_summaries)}\n\n"
        "Return compact JSON only."
    )

    raw = ""
    try:
        response = await client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            messages=[
                {"role": "system", "content": FIT_CRITIC_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            max_completion_tokens=4096,
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content or "{}"
        review = parse_intent_fit_review(json.loads(raw))
    except Exception as exc:
        logger.warning("run_table_fit_review failed: %s", exc)
        if debug_trace is not None:
            debug_trace.append({
                "stage": "table_fit_review_error",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "raw_output_preview": raw[:300] if raw else "(no output)",
            })
        return None

    if debug_trace is not None:
        debug_trace.append({
            "stage": "table_fit_review",
            "review": review.model_dump(),
        })
    return review
