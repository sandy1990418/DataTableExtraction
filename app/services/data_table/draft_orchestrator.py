"""Route a table plan to the appropriate draft composer."""

from __future__ import annotations

from app.config import Settings
from app.models.data_table import EvidenceBlock
from app.services.data_table.concept_workflow import run_concept_workflow
from app.services.data_table.result_summary_agent import ResultSummaryPlan
from app.services.data_table.source_table_summary import SourceTableSummary
from app.services.data_table.table_composer import (
    DraftDataTable,
    build_draft_from_source_table,
    compose_data_table,
    compose_long_form_from_source_tables,
    compose_result_summary,
)
from app.services.data_table.table_curator import CuratedTableBrief
from app.services.data_table.table_planner import DataTablePlan, _FALLBACK_PLAN


async def compose_draft_for_plan(
    *,
    hint: str,
    plan: DataTablePlan,
    evidence_store: list[EvidenceBlock],
    source_table_summaries: list[SourceTableSummary],
    settings: Settings,
    result_summary_plan: ResultSummaryPlan | None,
    curated_brief: CuratedTableBrief | None,
    debug_trace: list,
    stage: str = "table_composition",
    repair_errors: list[str] | None = None,
) -> DraftDataTable:
    is_fallback_plan = plan.reason == _FALLBACK_PLAN.reason
    draft: DraftDataTable | None = None
    method = ""

    if plan.table_purpose_type == "concept_summary" and not is_fallback_plan:
        draft = await run_concept_workflow(
            hint,
            plan,
            evidence_store,
            settings,
            curated_brief=curated_brief,
            debug_trace=debug_trace,
        )
        method = "concept_workflow"

    elif plan.table_purpose_type == "result_summary" and not is_fallback_plan:
        draft = await compose_result_summary(
            hint,
            plan,
            evidence_store,
            source_table_summaries,
            settings,
            result_summary_plan=result_summary_plan,
            curated_brief=curated_brief,
            repair_errors=repair_errors,
        )
        method = "llm_result_summary"

    elif plan.table_purpose_type == "raw_metric_extraction" and plan.table_format == "long":
        draft = compose_long_form_from_source_tables(plan, evidence_store, source_table_summaries)
        if draft:
            method = "deterministic_long_form_source_table"

    elif plan.table_purpose_type == "source_table_reconstruction":
        draft = build_draft_from_source_table(evidence_store, hint, min_score=0.0)
        if draft:
            method = "source_table_reconstruction"

    if draft is None and is_fallback_plan:
        draft = build_draft_from_source_table(evidence_store, hint)
        if draft:
            method = "source_table_fallback"

    if draft is None:
        draft = await compose_data_table(
            hint,
            plan,
            evidence_store,
            source_table_summaries,
            settings,
            result_summary_plan=result_summary_plan,
            curated_brief=curated_brief,
            repair_errors=repair_errors,
        )
        method = "llm_composer"

    debug_trace.append({
        "stage": stage,
        "method": method,
        "table_purpose_type": plan.table_purpose_type,
        "draft_row_count": len(draft.rows),
        "draft_headers": draft.headers,
    })
    return draft
