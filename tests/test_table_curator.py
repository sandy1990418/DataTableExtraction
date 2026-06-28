from __future__ import annotations

from app.services.data_table.table_curator import CuratedTableBrief, parse_curated_brief
from app.services.data_table.table_planner import (
    DataTablePlan,
    EvidenceDecision,
    PlannedColumn,
    apply_curated_brief_to_plan,
    plan_from_curated_brief,
)
from app.models.data_table import EvidenceBlock, SourceRef


def test_parse_curated_brief_normalizes_invalid_values():
    brief = parse_curated_brief({
        "user_goal": "整理架構差異",
        "recommended_purpose_type": "not-a-type",
        "table_format": "not-a-format",
        "ideal_columns": [
            {"name": "System", "value_type": "bad", "evidence_policy": "bad"},
            {"name": "evidence_strength"},
            {"name": "System"},
            "Key Difference",
        ],
        "candidate_rows": ["A", "", "B"],
        "confidence": 2,
    })

    assert brief.recommended_purpose_type == "system_comparison"
    assert brief.table_format == "wide"
    assert [c.name for c in brief.ideal_columns] == ["System", "Key Difference"]
    assert brief.ideal_columns[0].value_type == "string"
    assert brief.ideal_columns[0].evidence_policy == "mixed"
    assert brief.candidate_rows == ["A", "B"]
    assert brief.confidence == 1.0


def test_apply_curated_brief_to_plan_overrides_generic_schema():
    plan = DataTablePlan(
        table_title="T",
        table_purpose="P",
        table_purpose_type="result_summary",
        row_grain="unknown",
        table_format="wide",
        columns=[
            PlannedColumn(name="Method / System", description="d"),
            PlannedColumn(name="Representative Result", description="d"),
            PlannedColumn(name="Key Takeaway", description="d"),
        ],
        evidence_decisions=[EvidenceDecision(evidence_id="ev_1", decision="use", reason="")],
        candidate_rows=[],
        reason="planner",
    )
    brief = CuratedTableBrief(
        user_goal="Compare architecture and tradeoffs.",
        recommended_purpose_type="system_comparison",
        row_grain="system",
        ideal_columns=[
            {"name": "System", "description": "System name"},
            {"name": "Architecture", "description": "How it works"},
            {"name": "Tradeoff", "description": "User-relevant tradeoff"},
        ],
        candidate_rows=["A-MEM", "MemGPT"],
        confidence=0.8,
        reason="User asked for design comparison.",
    )

    revised = apply_curated_brief_to_plan(plan, brief)

    assert revised.table_purpose_type == "system_comparison"
    assert revised.row_grain == "system"
    assert [c.name for c in revised.columns] == ["System", "Architecture", "Tradeoff"]
    assert revised.candidate_rows == ["A-MEM", "MemGPT"]
    assert "Curator guidance applied" in revised.reason


def test_plan_from_curated_brief_builds_fallback_plan_with_evidence_decisions():
    brief = CuratedTableBrief(
        user_goal="Create a useful overview.",
        recommended_purpose_type="system_comparison",
        row_grain="system",
        ideal_columns=[
            {"name": "System", "description": "System name"},
            {"name": "Use Case", "description": "When to use it"},
            {"name": "Tradeoff", "description": "Decision-relevant tradeoff"},
        ],
        candidate_rows=["A", "B"],
        confidence=0.8,
        reason="No explicit user hint.",
    )
    block = EvidenceBlock(
        evidence_id="ev_1",
        source_id="src_1",
        kind="text_fact",
        text="System A and B are discussed.",
        source_ref=SourceRef(source_id="src_1", evidence_id="ev_1", kind="text_fact"),
    )

    plan = plan_from_curated_brief(brief, [block], hint="")

    assert plan.table_purpose_type == "system_comparison"
    assert [c.name for c in plan.columns] == ["System", "Use Case", "Tradeoff"]
    assert plan.candidate_rows == ["A", "B"]
    assert plan.evidence_decisions[0].evidence_id == "ev_1"
