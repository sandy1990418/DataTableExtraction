from __future__ import annotations

import io

from fastapi.testclient import TestClient
from pptx import Presentation

from app.main import create_app
from app.models.data_table import (
    DataTableColumn,
    DataTablePlan,
    DataTableSchema,
    GroundedCell,
    GroundedDataTable,
    GroundedRow,
    RowEntity,
)
from app.routes import data_table as data_table_route
from app.tools import file_store


def test_app_exposes_only_data_table_business_routes() -> None:
    routes = {
        (method, route.path)
        for route in create_app().routes
        for method in getattr(route, "methods", [])
    }

    assert ("POST", "/data-table") in routes
    assert ("GET", "/download/{token}") in routes
    removed_paths = {"/analyze", "/chat", "/evidence", "/health", "/outline", "/render"}
    assert not any(path in removed_paths for _, path in routes)


def _make_table() -> GroundedDataTable:
    return GroundedDataTable(
        **{
            "schema": DataTableSchema(
                title="Exported Results",
                intent="Summarize results",
                columns=[
                    DataTableColumn(
                        name="Model",
                        role="entity",
                        description="Model name",
                        required=True,
                    ),
                    DataTableColumn(
                        name="Score",
                        role="metric",
                        description="Model score",
                        value_type="number",
                    ),
                ],
            ),
            "rows": [
                GroundedRow(
                    entity=RowEntity(entity_id="model-a", name="Model A"),
                    cells={
                        "Model": GroundedCell(value="Model A", status="supported"),
                        "Score": GroundedCell(value=92.5, status="supported"),
                    },
                )
            ],
            "metrics": {"row_count": 1, "column_count": 2},
        }
    )


def test_data_table_request_schema_does_not_add_context_fields() -> None:
    properties = data_table_route.DataTableRequest.model_json_schema()["properties"]

    assert "audience" not in properties
    assert "decision_context" not in properties


def test_data_table_response_includes_downloadable_pptx(monkeypatch, tmp_path) -> None:
    async def fake_generate_data_table(**kwargs):
        return _make_table()

    monkeypatch.setattr(
        data_table_route,
        "generate_data_table_from_documents",
        fake_generate_data_table,
    )
    monkeypatch.setattr(file_store, "STORE_DIR", tmp_path)

    client = TestClient(create_app())
    response = client.post(
        "/data-table",
        json={"documents": [{"content": "# Results"}], "hint": "Summarize results"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["type"] == "data_table"
    assert "artifacts" in payload
    assert payload["pptx"]["type"] == "download"
    assert payload["pptx"]["filename"] == "Exported Results.pptx"

    download = client.get(payload["pptx"]["url"])
    assert download.status_code == 200
    presentation = Presentation(io.BytesIO(download.content))
    assert len(presentation.slides) == 1
    table_shape = next(
        shape for shape in presentation.slides[0].shapes if getattr(shape, "has_table", False)
    )
    assert table_shape.table.cell(1, 0).text == "Model A"
    assert table_shape.table.cell(1, 1).text == "92.5"


def test_data_table_response_includes_agent_summary_and_plan(monkeypatch, tmp_path) -> None:
    async def fake_generate_data_table(**kwargs):
        table_payload = _make_table().model_dump(by_alias=True)
        table_payload["summary"] = "The generated table compares one model result."
        table_payload["plan"] = DataTablePlan(
            source_summary="The source contains one model result.",
            key_findings=["Model A scored 92.5."],
            row_strategy="Use one row per model.",
            column_strategy="Use model and score columns.",
            source_gaps=[],
            reason="The source is compact and directly supports the requested table.",
        )
        return GroundedDataTable(**table_payload)

    monkeypatch.setattr(
        data_table_route,
        "generate_data_table_from_documents",
        fake_generate_data_table,
    )
    monkeypatch.setattr(file_store, "STORE_DIR", tmp_path)

    client = TestClient(create_app())
    response = client.post(
        "/data-table",
        json={"documents": [{"content": "# Results"}], "hint": "Summarize results"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["summary"] == "The generated table compares one model result."
    assert payload["plan"] == {
        "source_summary": "The source contains one model result.",
        "key_findings": ["Model A scored 92.5."],
        "row_strategy": "Use one row per model.",
        "column_strategy": "Use model and score columns.",
        "source_gaps": [],
        "reason": "The source is compact and directly supports the requested table.",
    }


def test_data_table_response_can_export_csv_only(monkeypatch, tmp_path) -> None:
    async def fake_generate_data_table(**kwargs):
        return _make_table()

    monkeypatch.setattr(
        data_table_route,
        "generate_data_table_from_documents",
        fake_generate_data_table,
    )
    monkeypatch.setattr(file_store, "STORE_DIR", tmp_path)

    client = TestClient(create_app())
    response = client.post(
        "/data-table",
        json={
            "documents": [{"content": "# Results"}],
            "output_formats": ["csv"],
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert "pptx" not in payload
    assert payload["csv"]["type"] == "download"
    assert payload["csv"]["filename"] == "Exported Results.csv"

    download = client.get(payload["csv"]["url"])
    assert download.status_code == 200
    assert download.headers["content-type"].startswith("text/csv")
    assert "Model,Score" in download.content.decode("utf-8-sig")
    assert "Model A,92.5" in download.content.decode("utf-8-sig")


def test_data_table_response_can_export_csv_and_pptx(monkeypatch, tmp_path) -> None:
    async def fake_generate_data_table(**kwargs):
        return _make_table()

    monkeypatch.setattr(
        data_table_route,
        "generate_data_table_from_documents",
        fake_generate_data_table,
    )
    monkeypatch.setattr(file_store, "STORE_DIR", tmp_path)

    client = TestClient(create_app())
    response = client.post(
        "/data-table",
        json={
            "documents": [{"content": "# Results"}],
            "output_formats": ["csv", "pptx"],
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert set(payload["artifacts"]) == {"csv", "pptx"}
    assert payload["csv"]["filename"] == "Exported Results.csv"
    assert payload["pptx"]["filename"] == "Exported Results.pptx"


def test_data_table_empty_evidence_flow_still_exports_pptx(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(file_store, "STORE_DIR", tmp_path)
    client = TestClient(create_app())

    response = client.post(
        "/data-table",
        json={"documents": [{"content": ""}], "analyze_images": False},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["table"] == {"headers": ["Entity"], "rows": []}
    assert payload["pptx"]["type"] == "download"
    assert client.get(payload["pptx"]["url"]).status_code == 200
