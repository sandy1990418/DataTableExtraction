"""Main pipeline: documents → GroundedDataTable (semantic plan-and-compose)."""

from __future__ import annotations

import logging

from app.config import Settings
from app.models.data_table import (
    DataTableColumn,
    DataTableSchema,
    GroundedDataTable,
)
from app.services.data_table.draft_orchestrator import compose_draft_for_plan
from app.services.data_table.evidence_store import build_evidence_store
from app.services.data_table.exporters import compute_table_metrics
from app.services.data_table.source_table_summary import summarize_source_tables
from app.services.data_table.result_summary_agent import ResultSummaryPlan, run_result_summary_agent
from app.services.data_table.table_curator import CuratedTableBrief, curate_table_request
from app.services.data_table.table_fit_critic import (
    apply_intent_review_to_plan,
    run_table_fit_review,
)
from app.services.data_table.table_composer import (
    compose_concept_summary,
    compose_data_table,
    compose_result_summary,
)
from app.services.data_table.table_planner import _FALLBACK_PLAN, plan_data_table
from app.services.data_table.table_verifier import verify_draft_table
from app.services.data_table.text_table_extractor import extract_tables_from_text_blocks, inject_extracted_tables

logger = logging.getLogger(__name__)

_REPAIR_ROUNDS = 1
_SEVERE_ERROR_KEYWORDS = ("excluded evidence", "quote not found", "numeric value", "no evidence_id")


async def generate_data_table(
    evidence_items: list,
    hint: str,
    settings: Settings,
    max_rows: int = 20,
    max_columns: int = 6,
) -> GroundedDataTable:
    debug_trace: list = []
    warnings: list[str] = []

    # Stage 1: evidence store
    evidence_store = build_evidence_store(evidence_items)
    if not evidence_store:
        warnings.append("No evidence found. Cannot generate data table.")
        return GroundedDataTable(
            **{"schema": _empty_schema(hint), "warnings": warnings, "debug_trace": debug_trace}
        )

    debug_trace.append({"stage": "evidence_store", "block_count": len(evidence_store)})

    # Stage 1b: extract structured tables from plain-text blocks
    extracted_tables = await extract_tables_from_text_blocks(
        evidence_store, settings, hint=hint, debug_trace=debug_trace
    )
    if extracted_tables:
        evidence_store = inject_extracted_tables(evidence_store, extracted_tables)
        debug_trace.append({
            "stage": "text_table_injection",
            "injected_count": len(extracted_tables),
        })

    # Stage 2: source table summaries (planner input, not final output)
    source_table_summaries = summarize_source_tables(evidence_store)
    debug_trace.append({
        "stage": "source_table_summary",
        "tables": [s.model_dump() for s in source_table_summaries],
    })

    # Stage 2a: editorial curation — choose a table shape that fits the user's
    # actual intent before the stricter grounded planner locks the schema.
    curated_brief: CuratedTableBrief | None = None
    if getattr(settings, "DATATABLE_CURATOR_ENABLED", True):
        curated_brief = await curate_table_request(
            hint, evidence_store, source_table_summaries, settings, debug_trace=debug_trace
        )

    # Stage 2b: ResultSummaryAgent — paper-level understanding before planning.
    # Only run when the evidence looks like academic benchmark content (numeric source
    # tables); for explanatory content (transcripts, articles) its method/baseline
    # framing degrades the plan into a forced academic table.
    has_numeric_tables = any(s.numeric_column_count > 0 for s in source_table_summaries)
    result_summary_plan: ResultSummaryPlan | None = None
    curator_prefers_concepts = (
        curated_brief is not None
        and curated_brief.confidence >= 0.65
        and curated_brief.recommended_purpose_type == "concept_summary"
    )
    if has_numeric_tables and not curator_prefers_concepts:
        result_summary_plan = await run_result_summary_agent(
            hint, evidence_store, source_table_summaries, settings, debug_trace=debug_trace
        )
    else:
        reason = (
            "curator selected concept_summary despite numeric tables"
            if curator_prefers_concepts
            else "no numeric source tables — content treated as explanatory (concept_summary path)"
        )
        debug_trace.append({
            "stage": "result_summary_agent_skipped",
            "reason": reason,
        })

    # Stage 3: LLM table planner
    plan = await plan_data_table(
        hint, evidence_store, source_table_summaries, settings,
        result_summary_plan=result_summary_plan,
        curated_brief=curated_brief,
        debug_trace=debug_trace,
    )
    debug_trace.append({
        "stage": "table_planning",
        "table_purpose_type": plan.table_purpose_type,
        "table_format": plan.table_format,
        "row_grain": plan.row_grain,
        "used_source_table_ids": [
            s.table_id for s in source_table_summaries
            if s.evidence_id not in {e.evidence_id for e in plan.excluded_source_tables}
            and any(
                d.evidence_id == s.evidence_id and d.decision in ("use", "maybe")
                for d in plan.evidence_decisions
            )
        ],
        "excluded_source_tables": [e.model_dump() for e in plan.excluded_source_tables],
        "candidate_rows": plan.candidate_rows,
        "excluded_candidate_rows": [e.model_dump() for e in plan.excluded_candidate_rows],
        "plan": plan.model_dump(),
    })
    if plan.warnings:
        warnings.extend(plan.warnings)

    # cap columns to max_columns
    if len(plan.columns) > max_columns:
        plan.columns = plan.columns[:max_columns]

    # Stage 4: compose. Priority routing by table_purpose_type:
    # result_summary → LLM result-summary composer; raw long form → deterministic
    # expansion; fallback plan → direct source-table reconstruction.
    is_fallback_plan = plan.reason == _FALLBACK_PLAN.reason
    draft = await compose_draft_for_plan(
        hint=hint,
        plan=plan,
        evidence_store=evidence_store,
        source_table_summaries=source_table_summaries,
        settings=settings,
        result_summary_plan=result_summary_plan,
        curated_brief=curated_brief,
        debug_trace=debug_trace,
    )

    # cap rows to max_rows
    if len(draft.rows) > max_rows:
        draft.rows = draft.rows[:max_rows]

    # Stage 4b: intent-fit critique. If the first draft is shaped poorly for
    # the user's actual request, revise schema/rows once before citation checks.
    if (
        curated_brief is not None
        and not is_fallback_plan
        and getattr(settings, "DATATABLE_FIT_REVIEW_ENABLED", True)
    ):
        review = await run_table_fit_review(
            hint, plan, draft, evidence_store, source_table_summaries, settings,
            curated_brief=curated_brief,
            debug_trace=debug_trace,
        )
        if review is not None and not review.ok:
            revised_plan, changed = apply_intent_review_to_plan(plan, review)
            if changed:
                repair_errors = review.repair_instructions or review.issues
                revised_draft = await compose_draft_for_plan(
                    hint=hint,
                    plan=revised_plan,
                    evidence_store=evidence_store,
                    source_table_summaries=source_table_summaries,
                    settings=settings,
                    result_summary_plan=result_summary_plan,
                    curated_brief=curated_brief,
                    debug_trace=debug_trace,
                    stage="intent_repair_composition",
                    repair_errors=repair_errors,
                )
                if revised_draft.rows:
                    plan = revised_plan
                    draft = revised_draft
                    if len(draft.rows) > max_rows:
                        draft.rows = draft.rows[:max_rows]
                    debug_trace.append({
                        "stage": "intent_repair_applied",
                        "issues": review.issues,
                        "repair_instructions": repair_errors,
                    })
                else:
                    warnings.append("Intent-fit repair produced no rows. Using original draft.")

    # Stage 5: deterministic verifier
    rows, schema, errors = verify_draft_table(draft, plan, evidence_store)
    debug_trace.append({
        "stage": "verification",
        "warnings": errors,
    })

    # Stage 5b: coverage check — if < 50% of candidate rows produced, trigger coverage repair
    candidate_count = len(plan.candidate_rows)
    excluded_labels_lower = {e.row_label.lower() for e in plan.excluded_candidate_rows}
    produced_labels_lower = {r.entity.name.lower() for r in rows}
    missing_candidates = [
        c for c in plan.candidate_rows
        if c.lower() not in produced_labels_lower and c.lower() not in excluded_labels_lower
    ]
    # Only repair rows the agent identified as primary systems
    if result_summary_plan and result_summary_plan.must_include:
        must_inc_lower = {m.lower() for m in result_summary_plan.must_include}
        missing_candidates = [c for c in missing_candidates if c.lower() in must_inc_lower]
    if candidate_count > 0 and len(missing_candidates) > candidate_count * 0.5 and not is_fallback_plan:
        logger.info(
            "Coverage gap: %d/%d candidates produced, triggering coverage repair",
            len(rows), candidate_count,
        )
        coverage_errors = [
            f"Missing rows for: {missing_candidates}. You MUST include a row for each of these methods/systems."
        ]
        if plan.table_purpose_type == "concept_summary":
            coverage_draft = await compose_concept_summary(
                hint, plan, evidence_store, settings,
                curated_brief=curated_brief,
                repair_errors=coverage_errors,
            )
        elif plan.table_purpose_type == "result_summary":
            coverage_draft = await compose_result_summary(
                hint, plan, evidence_store, source_table_summaries, settings,
                result_summary_plan=result_summary_plan,
                curated_brief=curated_brief,
                repair_errors=coverage_errors,
            )
        else:
            coverage_draft = await compose_data_table(
                hint, plan, evidence_store, source_table_summaries, settings,
                curated_brief=curated_brief,
                repair_errors=coverage_errors,
            )
        coverage_rows, coverage_schema, coverage_errors_out = verify_draft_table(coverage_draft, plan, evidence_store)
        debug_trace.append({
            "stage": "coverage_repair",
            "before_row_count": len(rows),
            "after_row_count": len(coverage_rows),
            "missing_candidates": missing_candidates,
        })
        if len(coverage_rows) > len(rows):
            rows, schema, errors = coverage_rows, coverage_schema, coverage_errors_out
        else:
            warnings.append(
                f"Coverage repair did not improve row count ({len(rows)}/{candidate_count} candidates). "
                f"Missing: {missing_candidates}"
            )

    # Stage 6: repair loop for severe citation errors
    severe_errors = [e for e in errors if any(kw in e for kw in _SEVERE_ERROR_KEYWORDS)]
    if severe_errors and _REPAIR_ROUNDS > 0:
        logger.info("Triggering citation repair loop: %d severe errors", len(severe_errors))
        if plan.table_purpose_type == "concept_summary" and not is_fallback_plan:
            repaired_draft = await compose_concept_summary(
                hint, plan, evidence_store, settings,
                curated_brief=curated_brief,
                repair_errors=severe_errors,
            )
        elif plan.table_purpose_type == "result_summary" and not is_fallback_plan:
            repaired_draft = await compose_result_summary(
                hint, plan, evidence_store, source_table_summaries, settings,
                result_summary_plan=result_summary_plan,
                curated_brief=curated_brief,
                repair_errors=severe_errors,
            )
        else:
            repaired_draft = await compose_data_table(
                hint, plan, evidence_store, source_table_summaries, settings,
                curated_brief=curated_brief,
                repair_errors=severe_errors,
            )
        repaired_rows, schema, repaired_errors = verify_draft_table(repaired_draft, plan, evidence_store)
        debug_trace.append({
            "stage": "citation_repair",
            "errors_before": len(severe_errors),
            "errors_after": len([e for e in repaired_errors if any(kw in e for kw in _SEVERE_ERROR_KEYWORDS)]),
        })
        if len(repaired_errors) <= len(errors):
            rows = repaired_rows
            errors = repaired_errors
        else:
            warnings.append("Citation repair loop did not improve the table. Using original output.")

    # forward non-severe errors as warnings
    for e in errors:
        if e not in warnings:
            warnings.append(e)

    if not rows:
        warnings.append("No rows were produced. Evidence may not support the requested table.")

    # Stage 7: final assembly debug trace
    final_labels_lower = {r.entity.name.lower() for r in rows}
    debug_trace.append({
        "stage": "final_assembly",
        "final_schema_source": "draft_headers",
        "draft_headers": draft.headers,
        "exported_headers": [c.name for c in schema.columns],
        "candidate_row_count": candidate_count,
        "produced_row_count": len(rows),
        "dropped_candidate_rows": [
            c for c in plan.candidate_rows if c.lower() not in final_labels_lower
        ],
    })

    data_table = GroundedDataTable(
        **{
            "schema": schema,
            "rows": rows,
            "warnings": warnings,
            "debug_trace": debug_trace,
        }
    )
    data_table.metrics = compute_table_metrics(data_table)
    return data_table


def _empty_schema(hint: str) -> DataTableSchema:
    return DataTableSchema(
        title="Empty Table",
        intent=hint or "No data available.",
        columns=[
            DataTableColumn(name="Entity", role="entity", description="No data.", required=True)
        ],
    )
