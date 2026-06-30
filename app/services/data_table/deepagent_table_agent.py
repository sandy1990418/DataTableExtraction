"""DeepAgent table agent, modeled after the reference report-agent contract."""

from __future__ import annotations

import base64
import json
import logging
import mimetypes
import re
import uuid
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from app.config import Settings
from app.models.data_table import (
    CellCitation,
    DataTableColumn,
    DataTablePlan,
    DataTableSchema,
    GroundedCell,
    GroundedDataTable,
    GroundedRow,
    RowEntity,
    SourceRef,
)
from app.models.schemas import DocumentInput
from app.services.data_table.exporters import compute_table_metrics
from app.services.image_analysis import analyze_images_batch

logger = logging.getLogger(__name__)

AGENT_NAME = "data-table-agent"
SKILLS_DIR = Path(__file__).resolve().parent / "skills"
DEFAULT_RECURSION_LIMIT = 30
_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")

SYSTEM_PROMPT = """
You are a data-table production agent. Use only the source material supplied by
the API. Never invent facts or citations.

For the requested table, call create_data_table. PPTX and CSV export happen
downstream; your job is only to produce the best structured table content.

You are already the data-table-agent. Never call another data table, report, or
presentation agent. Never use write_file for table output.

Your final response must briefly summarize the completed table and any
limitations or missing source support.
""".strip()

_INTERNAL_COLUMN_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in [
        r"^evidence(?:\s|_|-)*strength$",
        r"^evidence(?:\s|_|-)*score$",
        r"^evidence$",
        r"^confidence(?:\s|_|-)*(?:score|level)?$",
        r"^citation[s]?$",
        r"^source(?:\s|_|-)*(?:quote|evidence|id|ref|reference)$",
        r"^support(?:\s|_|-)*(?:level|score|status)?$",
        r"^verification(?:\s|_|-)*(?:status|notes?)?$",
        r"^grounding(?:\s|_|-)*(?:score|status)?$",
        r"^status$",
    ]
]


class DeepAgentTableError(RuntimeError):
    """Raised when the DeepAgent cannot produce a structured table."""


class SourceMaterialRef(BaseModel):
    source_id: str
    name: str
    kind: str = "document"
    title: str | None = None


class DeepAgentCellSpec(BaseModel):
    value: str | int | float | bool | None = None
    status: Literal["supported", "not_reported", "conflicting", "inferred"] = "not_reported"
    source_id: str | None = None
    quote: str | None = None


class DeepAgentRowSpec(BaseModel):
    row_label: str = Field(min_length=1, max_length=240)
    cells: dict[str, DeepAgentCellSpec] = Field(default_factory=dict)


class DeepAgentTableSpec(BaseModel):
    table_title: str = Field(default="Data Table", max_length=160)
    table_purpose: str = Field(default="", max_length=500)
    source_summary: str = Field(default="", max_length=1500)
    key_findings: list[str] = Field(default_factory=list, max_length=20)
    row_strategy: str = Field(default="", max_length=1000)
    column_strategy: str = Field(default="", max_length=1000)
    source_gaps: list[str] = Field(default_factory=list, max_length=20)
    table_purpose_type: Literal[
        "concept_summary",
        "result_summary",
        "raw_metric_extraction",
        "source_table_reconstruction",
        "system_comparison",
    ] = "result_summary"
    row_grain: str = Field(default="entity", max_length=120)
    table_format: Literal["wide", "long"] = "wide"
    headers: list[str] = Field(min_length=1, max_length=12)
    rows: list[DeepAgentRowSpec] = Field(default_factory=list, max_length=100)
    candidate_rows: list[str] = Field(default_factory=list, max_length=200)
    warnings: list[str] = Field(default_factory=list, max_length=20)
    notes: list[str] = Field(default_factory=list, max_length=20)
    reason: str = Field(default="", max_length=1000)


class DeepAgentTableResult(BaseModel):
    data_table: GroundedDataTable
    candidate_rows: list[str] = []
    agent_steps: int = 0


def _empty_schema(hint: str) -> DataTableSchema:
    return DataTableSchema(
        title="Empty Table",
        intent=hint or "No data available.",
        columns=[
            DataTableColumn(name="Entity", role="entity", description="No data.", required=True)
        ],
    )


def _empty_table(hint: str, warning: str) -> GroundedDataTable:
    table = GroundedDataTable(
        **{
            "schema": _empty_schema(hint),
            "summary": "No source material was available for table generation.",
            "plan": DataTablePlan(source_gaps=[warning], reason=warning),
            "warnings": [warning],
            "debug_trace": [],
        }
    )
    table.metrics = compute_table_metrics(table)
    return table


def _read_document(doc: DocumentInput, index: int) -> tuple[SourceMaterialRef, str, Path | None]:
    source_id = f"source_{index + 1}"
    if doc.file_path:
        path = Path(doc.file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {doc.file_path}")
        content = path.read_text()
        name = doc.name or path.name
        base_dir = Path(doc.base_dir) if doc.base_dir else path.parent
    else:
        content = doc.content
        name = doc.name or source_id
        base_dir = Path(doc.base_dir) if doc.base_dir else None
    return SourceMaterialRef(source_id=source_id, name=name, kind="document", title=name), content, base_dir


def _image_data_url(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


async def _image_material(
    source: SourceMaterialRef,
    content: str,
    base_dir: Path | None,
    settings: Settings,
    analyze_images: bool,
) -> tuple[list[SourceMaterialRef], list[str]]:
    refs: list[SourceMaterialRef] = []
    rendered: list[str] = []
    image_inputs = []
    image_meta = []

    for idx, (alt, raw_path) in enumerate(_IMAGE_RE.findall(content), start=1):
        image_source_id = f"{source.source_id}_image_{idx}"
        refs.append(
            SourceMaterialRef(
                source_id=image_source_id,
                name=f"{source.name} image {idx}",
                kind="image_analysis" if analyze_images else "image_reference",
                title=alt.strip() or raw_path.strip(),
            )
        )
        resolved = (base_dir / raw_path).resolve() if base_dir and not raw_path.startswith(("http://", "https://")) else None
        data_url = _image_data_url(resolved) if resolved else None
        image_meta.append((image_source_id, alt.strip(), raw_path.strip()))
        if data_url and analyze_images:
            image_inputs.append({"data_b64": data_url, "alt": alt.strip()})

    analyses = await analyze_images_batch(image_inputs, settings) if image_inputs else []
    analysis_index = 0
    for image_source_id, alt, raw_path in image_meta:
        if analysis_index < len(analyses):
            analysis = analyses[analysis_index]
            analysis_index += 1
            rendered.append(
                "\n".join([
                    f"[source_id={image_source_id}]",
                    "type=image_analysis",
                    f"parent_source={source.source_id}",
                    f"alt={alt}",
                    f"path={raw_path}",
                    json.dumps(analysis, ensure_ascii=False, indent=2),
                ])
            )
        else:
            rendered.append(
                "\n".join([
                    f"[source_id={image_source_id}]",
                    "type=image_reference",
                    f"parent_source={source.source_id}",
                    f"alt={alt}",
                    f"path={raw_path}",
                    "No visual analysis was available for this image.",
                ])
            )

    return refs, rendered


async def compose_source_material(
    documents: list[DocumentInput],
    settings: Settings,
    analyze_images: bool,
) -> tuple[str, list[SourceMaterialRef]]:
    refs: list[SourceMaterialRef] = []
    chunks: list[str] = []
    for index, doc in enumerate(documents):
        source, content, base_dir = _read_document(doc, index)
        refs.append(source)
        if content.strip():
            chunks.append(
                "\n".join([
                    f"[source_id={source.source_id}]",
                    "type=document",
                    f"name={source.name}",
                    content.strip(),
                ])
            )
        image_refs, image_chunks = await _image_material(
            source, content, base_dir, settings, analyze_images
        )
        refs.extend(image_refs)
        chunks.extend(image_chunks)
    return "\n\n---\n\n".join(chunks).strip(), refs


def compose_task(task: str, source_material: str) -> str:
    return (
        f"{task.strip()}\n\n"
        "Source material supplied by the API follows. Treat it as the complete "
        "upstream context for this isolated data-table-agent invocation.\n\n"
        f"{source_material.strip()}"
    )


async def generate_data_table_from_documents(
    documents: list[DocumentInput],
    hint: str,
    settings: Settings,
    analyze_images: bool = True,
    max_rows: int = 20,
    max_columns: int = 6,
) -> GroundedDataTable:
    source_material, sources = await compose_source_material(documents, settings, analyze_images)
    if not source_material:
        return _empty_table(hint, "No source material found. Cannot generate data table.")
    return await run_deepagent_table_agent(
        task=build_table_task(hint, max_rows=max_rows, max_columns=max_columns),
        source_material=source_material,
        sources=sources,
        settings=settings,
        max_rows=max_rows,
        max_columns=max_columns,
    )


def build_table_task(hint: str, *, max_rows: int, max_columns: int) -> str:
    requested_table = hint.strip() or "Create the most useful grounded data table."
    return (
        f"{requested_table}\n\n"
        "Before the final create_data_table call, inspect the source material and synthesize "
        "the useful information into source_summary, key_findings, row_strategy, "
        "column_strategy, and source_gaps. Then produce the final table content. "
        f"Keep the final table within {max_rows} rows and {max_columns} columns."
    )


def _json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)


def _make_tools(captured: dict[str, DeepAgentTableSpec]):
    @tool(args_schema=DeepAgentTableSpec)
    def create_data_table(
        table_title: str,
        table_purpose: str,
        source_summary: str,
        key_findings: list[str],
        row_strategy: str,
        column_strategy: str,
        source_gaps: list[str],
        table_purpose_type: Literal[
            "concept_summary",
            "result_summary",
            "raw_metric_extraction",
            "source_table_reconstruction",
            "system_comparison",
        ],
        row_grain: str,
        table_format: Literal["wide", "long"],
        headers: list[str],
        rows: list[DeepAgentRowSpec],
        candidate_rows: list[str] | None = None,
        warnings: list[str] | None = None,
        notes: list[str] | None = None,
        reason: str = "",
    ) -> str:
        """Create the final structured data table."""

        spec = DeepAgentTableSpec(
            table_title=table_title,
            table_purpose=table_purpose,
            source_summary=source_summary,
            key_findings=key_findings,
            row_strategy=row_strategy,
            column_strategy=column_strategy,
            source_gaps=source_gaps,
            table_purpose_type=table_purpose_type,
            row_grain=row_grain,
            table_format=table_format,
            headers=headers,
            rows=rows,
            candidate_rows=candidate_rows or [],
            warnings=warnings or [],
            notes=notes or [],
            reason=reason,
        )
        captured["spec"] = spec
        return _json({
            "status": "done",
            "table_title": spec.table_title,
            "column_count": len(spec.headers),
            "row_count": len(spec.rows),
        })

    return [create_data_table]


def _chat_model(settings: Settings) -> ChatOpenAI:
    kwargs: dict[str, Any] = {"model": settings.OPENAI_MODEL, "temperature": 0.0}
    if settings.OPENAI_API_KEY:
        kwargs["api_key"] = settings.OPENAI_API_KEY
    if settings.OPENAI_BASE_URL:
        kwargs["base_url"] = settings.OPENAI_BASE_URL
    return ChatOpenAI(**kwargs)


def _profile_key(model_name: str) -> str:
    return model_name if ":" in model_name else f"openai:{model_name}"


def _create_agent(settings: Settings, tools: list[Any]):
    try:
        from deepagents import FilesystemPermission, create_deep_agent
        from deepagents.backends import CompositeBackend, FilesystemBackend
        from deepagents.profiles import (
            GeneralPurposeSubagentProfile,
            HarnessProfile,
            register_harness_profile,
        )
    except ImportError as exc:
        raise DeepAgentTableError(
            "deepagents is not installed. Run `uv sync` before using data-table generation."
        ) from exc

    register_harness_profile(
        _profile_key(settings.OPENAI_MODEL),
        HarnessProfile(general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False)),
    )
    backend = CompositeBackend(
        default=FilesystemBackend(root_dir=Path("/private/tmp"), virtual_mode=True),
        routes={"/skills/": FilesystemBackend(root_dir=SKILLS_DIR, virtual_mode=True)},
    )
    return create_deep_agent(
        model=_chat_model(settings),
        name=AGENT_NAME,
        system_prompt=SYSTEM_PROMPT,
        tools=tools,
        skills=["/skills/"],
        backend=backend,
        permissions=[FilesystemPermission(operations=["write"], paths=["/**"], mode="deny")],
        debug=getattr(settings, "DATATABLE_DEEPAGENT_DEBUG", False),
    )


def _message_text(message: Any) -> str:
    content = message.get("content", message) if isinstance(message, dict) else getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return str(content)


def _extract_json_object(text: str) -> dict | None:
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for offset, char in enumerate(text[start:], start=start):
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : offset + 1])
                except json.JSONDecodeError:
                    return None
    return None


def _extract_spec_from_messages(messages: list[Any]) -> DeepAgentTableSpec | None:
    for message in reversed(messages):
        if isinstance(message, AIMessage) and getattr(message, "tool_calls", None):
            for tool_call in message.tool_calls or []:
                if tool_call.get("name") == "create_data_table":
                    try:
                        return DeepAgentTableSpec.model_validate(tool_call.get("args") or {})
                    except Exception:
                        continue

        data = _extract_json_object(_message_text(message))
        if data and "headers" in data and "rows" in data:
            try:
                return DeepAgentTableSpec.model_validate(data)
            except Exception:
                continue
    return None


def _clean_headers(headers: list[str], max_columns: int) -> list[str]:
    cleaned = [str(header).strip() for header in headers if str(header).strip()]
    filtered = []
    seen: set[str] = set()
    for header in cleaned:
        if any(pattern.match(header) for pattern in _INTERNAL_COLUMN_PATTERNS):
            continue
        key = header.lower()
        if key in seen:
            continue
        seen.add(key)
        filtered.append(header)
    return filtered[:max_columns] or ["Entity", "Summary"]


def _normalize_value(value: Any) -> str | int | float | bool | None:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, list):
        parts = [_normalize_value(item) for item in value]
        rendered = [str(item) for item in parts if item not in (None, "")]
        return "; ".join(rendered) if rendered else None
    if isinstance(value, dict):
        for key in ("value", "text", "name", "label", "summary"):
            if key in value:
                return _normalize_value(value[key])
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return str(value)


def _column_role(header: str, index: int) -> Literal[
    "entity",
    "attribute",
    "metric",
    "date",
    "category",
    "notes",
]:
    if index == 0:
        return "entity"
    lower = header.lower()
    if any(term in lower for term in ("score", "accuracy", "f1", "bleu", "result", "%", "value")):
        return "metric"
    if any(term in lower for term in ("date", "time", "year")):
        return "date"
    if any(term in lower for term in ("note", "takeaway", "source", "reason", "limitation")):
        return "notes"
    if any(term in lower for term in ("type", "category", "dataset", "benchmark", "group")):
        return "category"
    return "attribute"


def _value_type(header: str, rows: list[DeepAgentRowSpec]) -> Literal[
    "string",
    "number",
    "boolean",
    "date",
    "enum",
    "list",
    "unknown",
]:
    values = [
        row.cells.get(header).value
        for row in rows
        if row.cells.get(header) is not None and row.cells[header].value not in (None, "")
    ]
    if values and all(isinstance(value, bool) for value in values):
        return "boolean"
    if values and sum(isinstance(value, (int, float)) for value in values) >= len(values) * 0.5:
        return "number"
    if _column_role(header, 1) == "metric":
        return "number"
    if _column_role(header, 1) == "date":
        return "date"
    return "string"


def _entity_id(label: str) -> str:
    slug = re.sub(r"\W+", "_", label.lower()).strip("_")
    return slug[:40] or "row"


def _source_ref(source: SourceMaterialRef) -> SourceRef:
    return SourceRef(
        source_id=source.source_id,
        evidence_id=source.source_id,
        document_name=source.name,
        kind=source.kind,
        title=source.title,
    )


def _cell_to_grounded(
    cell: DeepAgentCellSpec,
    sources: dict[str, SourceMaterialRef],
    warnings: list[str],
    *,
    row_label: str,
    column_name: str,
) -> GroundedCell:
    status: Literal[
        "supported",
        "not_reported",
        "conflicting",
        "inferred",
        "unsupported",
    ] = cell.status
    citations: list[CellCitation] = []
    source_id = cell.source_id

    if status != "not_reported":
        source = sources.get(source_id or "")
        if source and cell.quote:
            support_type = "inferred" if status == "inferred" else "conflicting" if status == "conflicting" else "direct"
            citations.append(
                CellCitation(
                    source_ref=_source_ref(source),
                    quote=cell.quote,
                    support_type=support_type,  # type: ignore[arg-type]
                )
            )
        elif status == "supported":
            status = "unsupported"
            detail = "unknown source_id" if source_id else "missing source_id"
            warnings.append(f"{row_label}/{column_name}: {detail}")

    return GroundedCell(
        value=_normalize_value(cell.value),
        status=status,
        citations=citations,
        confidence=0.9 if status == "supported" and citations else 0.7 if status == "inferred" else 0.0,
    )


def grounded_table_from_spec(
    spec: DeepAgentTableSpec,
    sources: list[SourceMaterialRef],
    hint: str,
    max_rows: int,
    max_columns: int,
) -> GroundedDataTable:
    headers = _clean_headers(spec.headers, max_columns)
    warnings = list(spec.warnings)
    source_index = {source.source_id: source for source in sources}
    columns = [
        DataTableColumn(
            name=header,
            role=_column_role(header, index),
            description=header,
            value_type=_value_type(header, spec.rows),
            required=index == 0,
        )
        for index, header in enumerate(headers)
    ]
    grounded_rows: list[GroundedRow] = []

    seen: set[str] = set()
    for row_spec in spec.rows[:max_rows]:
        row_label = row_spec.row_label.strip()
        if not row_label or row_label.lower() in seen:
            continue
        seen.add(row_label.lower())

        cells: dict[str, GroundedCell] = {}
        source_refs = []
        for column in columns:
            raw_cell = row_spec.cells.get(column.name) or DeepAgentCellSpec()
            if column.role == "entity" and raw_cell.value in (None, ""):
                raw_cell = DeepAgentCellSpec(value=row_label, status="supported")
            grounded_cell = _cell_to_grounded(
                raw_cell,
                source_index,
                warnings,
                row_label=row_label,
                column_name=column.name,
            )
            if column.role == "entity" and grounded_cell.status == "unsupported":
                grounded_cell.status = "supported"
            for citation in grounded_cell.citations:
                source_refs.append(citation.source_ref)
            cells[column.name] = grounded_cell

        unique_refs = []
        seen_refs: set[tuple[str, str]] = set()
        for ref in source_refs:
            key = (ref.source_id, ref.evidence_id)
            if key not in seen_refs:
                seen_refs.add(key)
                unique_refs.append(ref)

        grounded_rows.append(
            GroundedRow(
                entity=RowEntity(
                    entity_id=_entity_id(row_label),
                    name=row_label,
                    source_refs=unique_refs,
                    confidence=0.8,
                ),
                cells=cells,
            )
        )

    table = GroundedDataTable(
        **{
            "schema": DataTableSchema(
                title=spec.table_title.strip() or "Data Table",
                intent=spec.table_purpose.strip() or hint or "Generate a grounded data table.",
                columns=columns,
            ),
            "rows": grounded_rows,
            "summary": spec.source_summary.strip(),
            "plan": DataTablePlan(
                source_summary=spec.source_summary.strip(),
                key_findings=[finding.strip() for finding in spec.key_findings if finding.strip()],
                row_strategy=spec.row_strategy.strip(),
                column_strategy=spec.column_strategy.strip(),
                source_gaps=[gap.strip() for gap in spec.source_gaps if gap.strip()],
                reason=spec.reason.strip(),
            ),
            "warnings": warnings,
        }
    )
    table.metrics = compute_table_metrics(table)
    return table


def result_from_spec(
    spec: DeepAgentTableSpec,
    sources: list[SourceMaterialRef],
    hint: str,
    max_rows: int,
    max_columns: int,
) -> DeepAgentTableResult:
    table = grounded_table_from_spec(
        spec=spec,
        sources=sources,
        hint=hint,
        max_rows=max_rows,
        max_columns=max_columns,
    )
    return DeepAgentTableResult(data_table=table, candidate_rows=list(spec.candidate_rows))


async def run_deepagent_table_agent(
    task: str,
    source_material: str,
    sources: list[SourceMaterialRef],
    settings: Settings,
    *,
    max_rows: int,
    max_columns: int,
) -> GroundedDataTable:
    captured: dict[str, DeepAgentTableSpec] = {}
    agent = _create_agent(settings, _make_tools(captured))
    final_task = compose_task(task, source_material)
    thread_id = f"{AGENT_NAME}-{uuid.uuid4()}"
    try:
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": final_task}]},
            config={
                "configurable": {"thread_id": thread_id},
                "run_name": AGENT_NAME,
                "recursion_limit": getattr(
                    settings,
                    "DATATABLE_DEEPAGENT_RECURSION_LIMIT",
                    DEFAULT_RECURSION_LIMIT,
                ),
            },
        )
    except Exception as exc:
        raise DeepAgentTableError(f"DeepAgent invocation failed: {exc}") from exc

    messages = result.get("messages", []) if isinstance(result, dict) else []
    spec = captured.get("spec") or _extract_spec_from_messages(messages)
    if spec is None:
        raise DeepAgentTableError("DeepAgent did not call create_data_table.")

    agent_result = result_from_spec(
        spec=spec,
        sources=sources,
        hint=task,
        max_rows=max_rows,
        max_columns=max_columns,
    )
    agent_result.data_table.debug_trace = [
        {
            "stage": "deepagent_table",
            "thread_id": thread_id,
            "agent_steps": len(messages),
            "source_count": len(sources),
            "headers": [column.name for column in agent_result.data_table.schema_.columns],
            "row_count": len(agent_result.data_table.rows),
            "reason": spec.reason,
        }
    ]
    agent_result.data_table.metrics = compute_table_metrics(agent_result.data_table)
    return agent_result.data_table
