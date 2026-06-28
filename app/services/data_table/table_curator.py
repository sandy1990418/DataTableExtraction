"""Editorial table curation before schema planning.

This stage asks a model to read richer evidence context and decide what table a
human would build for the user's actual request.  It is intentionally upstream of
the stricter grounded planner/composer path: the brief shapes the table, while
later stages still handle citations and verification.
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
SynthesisPolicy = Literal["curated_synthesis", "strict_extraction", "source_reconstruction"]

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
_SYNTHESIS_POLICIES = {"curated_synthesis", "strict_extraction", "source_reconstruction"}


class CuratedColumn(BaseModel):
    name: str
    description: str = ""
    value_type: ValueType = "string"
    evidence_policy: EvidencePolicy = "mixed"


class CuratedTableBrief(BaseModel):
    user_goal: str = ""
    recommended_purpose_type: PurposeType = "system_comparison"
    row_grain: str = ""
    table_format: TableFormat = "wide"
    ideal_columns: list[CuratedColumn] = []
    candidate_rows: list[str] = []
    must_answer_questions: list[str] = []
    synthesis_policy: SynthesisPolicy = "curated_synthesis"
    evidence_strategy: str = ""
    warnings: list[str] = []
    confidence: float = 0.0
    reason: str = ""


CURATOR_SYSTEM = """\
You are an editorial table curator. Your job is NOT to fill the table yet.
Read the user's request and available evidence, then decide what table would be
most useful to a human reader.

Optimize for fit to the user's intent:
- The user's request may be empty, vague, or naive. Do not require the user to
  know the right table type upfront. Infer a useful default from the evidence.
- Identify the real job-to-be-done behind the request.
- Choose row grain and columns that answer that job, even if source tables use a
  different shape.
- Prefer a concise curated synthesis table when the user asks to understand or
  compare content.
- Prefer strict extraction only when the user asks for raw values, every number,
  or an exact source-table reproduction.
- Do not force academic benchmark columns onto explanatory or product/system
  comparison requests.
- If important information is not directly tabular, include text-backed columns.
- Columns must be user-facing content columns. Do NOT include internal evaluation
  columns such as evidence_strength, evidence score, confidence, citations,
  source id, status, support level, or verification notes. Evidence details are
  handled separately by the pipeline.
- Use a report-editor style: rows and columns should help the user understand,
  compare, or decide. Avoid database/debug terminology.
- With no explicit request:
  - If there is one clear source table and little surrounding text, reconstruct it.
  - If evidence explains concepts/topics, create a concept_summary.
  - If evidence compares systems with numeric results, create a result_summary.
  - If evidence describes several systems/products without a single benchmark
    focus, create a system_comparison.

Return compact JSON only:
{
  "user_goal": "...",
  "recommended_purpose_type": "concept_summary | result_summary | raw_metric_extraction | source_table_reconstruction | system_comparison",
  "row_grain": "...",
  "table_format": "wide | long",
  "ideal_columns": [{"name": "...", "description": "...", "value_type": "string|number|boolean|date|list|unknown", "evidence_policy": "source_table|text|mixed"}],
  "candidate_rows": ["..."],
  "must_answer_questions": ["..."],
  "synthesis_policy": "curated_synthesis | strict_extraction | source_reconstruction",
  "evidence_strategy": "...",
  "warnings": ["..."],
  "confidence": 0.0,
  "reason": "..."
}
"""


def _safe_list(value) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _clean_choice(value: str, allowed: set[str], default: str) -> str:
    value = str(value or "").strip()
    return value if value in allowed else default


def _parse_columns(raw_columns) -> list[CuratedColumn]:
    columns: list[CuratedColumn] = []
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
            CuratedColumn(
                name=name,
                description=str(raw.get("description") or name).strip(),
                value_type=_clean_choice(raw.get("value_type", "string"), _VALUE_TYPES, "string"),  # type: ignore[arg-type]
                evidence_policy=_clean_choice(raw.get("evidence_policy", "mixed"), _EVIDENCE_POLICIES, "mixed"),  # type: ignore[arg-type]
            )
        )
    return columns


def parse_curated_brief(data: dict) -> CuratedTableBrief:
    try:
        confidence = float(data.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    return CuratedTableBrief(
        user_goal=str(data.get("user_goal", "")).strip(),
        recommended_purpose_type=_clean_choice(
            data.get("recommended_purpose_type", "system_comparison"),
            _PURPOSE_TYPES,
            "system_comparison",
        ),  # type: ignore[arg-type]
        row_grain=str(data.get("row_grain", "")).strip(),
        table_format=_clean_choice(data.get("table_format", "wide"), _TABLE_FORMATS, "wide"),  # type: ignore[arg-type]
        ideal_columns=_parse_columns(data.get("ideal_columns", [])),
        candidate_rows=_safe_list(data.get("candidate_rows", [])),
        must_answer_questions=_safe_list(data.get("must_answer_questions", [])),
        synthesis_policy=_clean_choice(
            data.get("synthesis_policy", "curated_synthesis"),
            _SYNTHESIS_POLICIES,
            "curated_synthesis",
        ),  # type: ignore[arg-type]
        evidence_strategy=str(data.get("evidence_strategy", "")).strip(),
        warnings=_safe_list(data.get("warnings", [])),
        confidence=confidence,
        reason=str(data.get("reason", "")).strip(),
    )


def render_curated_brief(brief: CuratedTableBrief) -> str:
    return json.dumps(brief.model_dump(), ensure_ascii=False, indent=2)


def _format_source_tables(summaries: list[SourceTableSummary]) -> str:
    if not summaries:
        return "(no structured source tables)"
    lines: list[str] = []
    for s in summaries[:20]:
        sample = "\n".join("  | " + " | ".join(row) for row in s.sample_rows[:5])
        labels = ", ".join(s.all_row_labels[:80]) or "(unknown)"
        lines.append(
            f"[{s.table_id} / {s.evidence_id}] {s.title or 'untitled'}\n"
            f"  headers: {s.headers}\n"
            f"  rows: {s.row_count}; numeric columns: {s.numeric_column_count}; "
            f"guessed grain: {s.guessed_row_grain}\n"
            f"  row labels: {labels}\n"
            f"{sample}"
        )
    return "\n\n".join(lines)


def _format_rich_evidence(
    evidence_store: list[EvidenceBlock],
    *,
    max_items: int = 60,
    char_limit: int = 1800,
) -> str:
    lines: list[str] = []
    for block in evidence_store:
        text = (block.text or "").strip()
        table = (block.table_markdown or "").strip()
        if not text and not table:
            continue
        table_section = f"\nTable markdown:\n{table[:2500]}" if table else ""
        lines.append(
            f"[evidence_id={block.evidence_id}] "
            f"{block.document_name or block.source_id} / {block.title or ''}\n"
            f"{text[:char_limit]}{table_section}"
        )
        if len(lines) >= max_items:
            break
    return "\n\n---\n\n".join(lines) or "(no evidence text)"


async def curate_table_request(
    hint: str,
    evidence_store: list[EvidenceBlock],
    source_table_summaries: list[SourceTableSummary],
    settings: Settings,
    debug_trace: list | None = None,
) -> CuratedTableBrief | None:
    if not evidence_store:
        return None

    client = make_client(settings)
    request_text = hint.strip() or (
        "(No explicit user request. Infer the most useful table from the evidence.)"
    )
    user_msg = (
        f"User request: {request_text}\n\n"
        f"Source table inventory:\n{_format_source_tables(source_table_summaries)}\n\n"
        f"Richer evidence excerpts:\n{_format_rich_evidence(evidence_store)}\n\n"
        "Return compact JSON only."
    )

    raw = ""
    try:
        response = await client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            messages=[
                {"role": "system", "content": CURATOR_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            max_completion_tokens=4096,
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content or "{}"
        brief = parse_curated_brief(json.loads(raw))
    except Exception as exc:
        logger.warning("curate_table_request failed: %s", exc)
        if debug_trace is not None:
            debug_trace.append({
                "stage": "table_curator_error",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "raw_output_preview": raw[:300] if raw else "(no output)",
            })
        return None

    if debug_trace is not None:
        debug_trace.append({
            "stage": "table_curator",
            "brief": brief.model_dump(),
        })
    return brief
