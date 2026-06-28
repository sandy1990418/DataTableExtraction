from __future__ import annotations

from app.services.data_table.table_fit_critic import (
    apply_intent_review_to_plan,
    parse_intent_fit_review,
)
from app.services.data_table.table_planner import DataTablePlan, PlannedColumn


def _plan() -> DataTablePlan:
    return DataTablePlan(
        table_title="T",
        table_purpose="P",
        table_purpose_type="result_summary",
        row_grain="method",
        columns=[
            PlannedColumn(name="Method / System", description="d"),
            PlannedColumn(name="Representative Result", description="d"),
            PlannedColumn(name="Key Takeaway", description="d"),
        ],
        evidence_decisions=[],
        reason="planner",
    )


def test_parse_intent_fit_review_normalizes_suggestions():
    review = parse_intent_fit_review({
        "ok": False,
        "issues": ["wrong shape"],
        "suggested_purpose_type": "system_comparison",
        "suggested_table_format": "wide",
        "suggested_columns": [
            {"name": "System", "value_type": "bad"},
            {"name": "Evidence Strength"},
            {"name": "Architecture"},
            "Decision Relevance",
        ],
        "suggested_candidate_rows": ["A", "", "B"],
    })

    assert review.ok is False
    assert review.suggested_purpose_type == "system_comparison"
    assert review.suggested_table_format == "wide"
    assert [c.name for c in review.suggested_columns] == [
        "System",
        "Architecture",
        "Decision Relevance",
    ]
    assert review.suggested_columns[0].value_type == "string"
    assert review.suggested_candidate_rows == ["A", "B"]


def test_apply_intent_review_to_plan_updates_schema_and_rows():
    review = parse_intent_fit_review({
        "ok": False,
        "reason": "User asked for design tradeoffs, not benchmark summary.",
        "suggested_purpose_type": "system_comparison",
        "suggested_row_grain": "system",
        "suggested_columns": [
            {"name": "System", "description": "System name"},
            {"name": "Architecture", "description": "Design"},
            {"name": "Tradeoff", "description": "Decision-relevant tradeoff"},
        ],
        "suggested_candidate_rows": ["A-MEM", "MemGPT"],
    })

    revised, changed = apply_intent_review_to_plan(_plan(), review)

    assert changed is True
    assert revised.table_purpose_type == "system_comparison"
    assert revised.row_grain == "system"
    assert [c.name for c in revised.columns] == ["System", "Architecture", "Tradeoff"]
    assert revised.candidate_rows == ["A-MEM", "MemGPT"]
    assert "Intent-fit review applied" in revised.reason


def test_apply_intent_review_to_plan_noop_when_ok():
    plan = _plan()
    review = parse_intent_fit_review({"ok": True})
    revised, changed = apply_intent_review_to_plan(plan, review)
    assert changed is False
    assert revised is plan
