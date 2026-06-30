from __future__ import annotations

import pytest

from app.services.data_table import deepagent_table_agent as agent
from app.services.data_table.deepagent_table_agent import (
    DeepAgentCellSpec,
    DeepAgentRowSpec,
    DeepAgentTableSpec,
    SourceMaterialRef,
)


GROUNDING_HELPER_NAMES = (
    "grounded_table_from_spec",
    "grounded_data_table_from_spec",
    "data_table_from_spec",
    "convert_spec_to_grounded_table",
)


def _sources() -> list[SourceMaterialRef]:
    return [
        SourceMaterialRef(
            source_id="source_1",
            name="paper.pdf",
            kind="document",
            title="paper.pdf",
        )
    ]


def _convert_spec_to_grounded_table(
    spec: DeepAgentTableSpec,
    monkeypatch: pytest.MonkeyPatch,
):
    def fail_if_legacy_verifier_is_used(*_args, **_kwargs):
        raise AssertionError("DeepAgent spec grounding must not call a legacy verifier")

    if hasattr(agent, "verify_draft_table"):
        monkeypatch.setattr(agent, "verify_draft_table", fail_if_legacy_verifier_is_used)

    common_kwargs = {
        "spec": spec,
        "sources": _sources(),
        "hint": "Compare methods by accuracy.",
        "max_rows": 10,
        "max_columns": 6,
    }
    for helper_name in GROUNDING_HELPER_NAMES:
        helper = getattr(agent, helper_name, None)
        if helper is not None:
            return helper(**common_kwargs)

    result_from_spec = getattr(agent, "result_from_spec", None)
    if result_from_spec is not None:
        maybe_table = result_from_spec(**common_kwargs)
        if _looks_like_grounded_table(maybe_table):
            return maybe_table

    pytest.fail(
        "Expected deepagent_table_agent to expose a public DeepAgentTableSpec -> "
        "GroundedDataTable helper. Tried: "
        f"{', '.join(GROUNDING_HELPER_NAMES)}. "
        "If result_from_spec remains plan/draft-only, add a thin final grounding helper "
        "and update this resolver."
    )


def _looks_like_grounded_table(table) -> bool:
    return _schema(table) is not None and _field(table, "rows") is not None and _field(table, "metrics") is not None


def _field(obj, name: str, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _schema(table):
    if isinstance(table, dict):
        return table.get("schema") or table.get("schema_")
    return getattr(table, "schema_", None)


def _headers(table) -> list[str]:
    columns = _field(_schema(table), "columns", [])
    return [_field(column, "name") for column in columns]


def _rows(table):
    return _field(table, "rows", [])


def _row_name(row) -> str:
    return _field(_field(row, "entity"), "name")


def _cell(row, column_name: str):
    return _field(row, "cells")[column_name]


def _cell_value(row, column_name: str):
    return _field(_cell(row, column_name), "value")


def _cell_status(row, column_name: str):
    return _field(_cell(row, column_name), "status")


def _cell_citations(row, column_name: str):
    return _field(_cell(row, column_name), "citations", [])


def _citation_evidence_id(citation) -> str:
    return _field(_field(citation, "source_ref"), "evidence_id")


def _citation_quote(citation) -> str:
    return _field(citation, "quote")


def _warnings(table) -> list[str]:
    return _field(table, "warnings", [])


def _metrics(table) -> dict:
    return _field(table, "metrics", {})


def test_deepagent_spec_converts_to_grounded_table_without_legacy_verifier(monkeypatch):
    spec = DeepAgentTableSpec(
        table_title="Method Accuracy",
        table_purpose="Compare methods by benchmark accuracy.",
        source_summary="The benchmark source reports A-MEM accuracy.",
        key_findings=["A-MEM reports accuracy 91.2."],
        row_strategy="Use one row per method.",
        column_strategy="Compare method, accuracy, and takeaway.",
        source_gaps=["Only one benchmark row is supplied."],
        table_purpose_type="result_summary",
        row_grain="method",
        table_format="wide",
        headers=["Method", "Accuracy", "Takeaway"],
        rows=[
            DeepAgentRowSpec(
                row_label="A-MEM",
                cells={
                    "Method": DeepAgentCellSpec(
                        value="A-MEM",
                        status="supported",
                        source_id="source_1",
                        quote="A-MEM accuracy 91.2",
                    ),
                    "Accuracy": DeepAgentCellSpec(
                        value="91.2",
                        status="supported",
                        source_id="source_1",
                        quote="A-MEM accuracy 91.2",
                    ),
                    "Takeaway": DeepAgentCellSpec(
                        value="best reported result",
                        status="inferred",
                        source_id="source_1",
                        quote="best reported result",
                    ),
                },
            )
        ],
        warnings=["limited benchmark coverage"],
        reason="DeepAgent selected the reported benchmark row.",
    )

    table = _convert_spec_to_grounded_table(spec, monkeypatch)

    assert _headers(table) == ["Method", "Accuracy", "Takeaway"]
    assert len(_rows(table)) == 1
    row = _rows(table)[0]
    assert _row_name(row) == "A-MEM"
    assert _cell_value(row, "Method") == "A-MEM"
    assert _cell_value(row, "Accuracy") == "91.2"
    assert _cell_value(row, "Takeaway") == "best reported result"
    assert table.summary == "The benchmark source reports A-MEM accuracy."
    assert table.plan.key_findings == ["A-MEM reports accuracy 91.2."]
    assert table.plan.row_strategy == "Use one row per method."
    assert table.plan.column_strategy == "Compare method, accuracy, and takeaway."
    assert table.plan.source_gaps == ["Only one benchmark row is supplied."]

    accuracy_citations = _cell_citations(row, "Accuracy")
    assert len(accuracy_citations) == 1
    assert _citation_evidence_id(accuracy_citations[0]) == "source_1"
    assert _citation_quote(accuracy_citations[0]) == "A-MEM accuracy 91.2"
    assert "limited benchmark coverage" in _warnings(table)
    assert _metrics(table)["row_count"] == 1
    assert _metrics(table)["column_count"] == 3
    assert _metrics(table)["citation_count"] >= 2


def test_deepagent_spec_with_missing_evidence_keeps_cells_without_citations(monkeypatch):
    spec = DeepAgentTableSpec(
        table_title="Method Accuracy",
        table_purpose="Compare methods by benchmark accuracy.",
        table_purpose_type="result_summary",
        row_grain="method",
        table_format="wide",
        headers=["Method", "Accuracy", "Takeaway"],
        rows=[
            DeepAgentRowSpec(
                row_label="Uncited Method",
                cells={
                    "Method": DeepAgentCellSpec(value="Uncited Method", status="supported"),
                    "Accuracy": DeepAgentCellSpec(
                        value="88.0",
                        status="supported",
                        source_id="source_missing",
                        quote="Uncited Method accuracy 88.0",
                    ),
                    "Takeaway": DeepAgentCellSpec(value=None, status="not_reported"),
                },
            )
        ],
        warnings=["missing source id should not abort grounding"],
    )

    table = _convert_spec_to_grounded_table(spec, monkeypatch)

    row = _rows(table)[0]
    assert _cell_value(row, "Accuracy") == "88.0"
    assert _cell_status(row, "Accuracy") == "unsupported"
    assert _cell_citations(row, "Accuracy") == []
    assert _cell_status(row, "Takeaway") == "not_reported"
    assert _cell_citations(row, "Takeaway") == []
    assert "missing source id should not abort grounding" in _warnings(table)
    assert _metrics(table)["row_count"] == 1
    assert _metrics(table)["citation_count"] == 0
