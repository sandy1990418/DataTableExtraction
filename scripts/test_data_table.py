#!/usr/bin/env python3
"""Smoke test for the DeepAgent data table workflow.

Usage:
    python scripts/test_data_table.py [path/to/sample.md]

Outputs:
    data_table.json
    data_table.csv
    data_table_citations.csv
    data_table_debug.json
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

# ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings
from app.models.schemas import DocumentInput
from app.services.data_table.exporters import (
    compute_table_metrics,
    to_debug_json,
    to_simple_table,
    write_citations_csv,
    write_debug_json,
    write_table_csv,
)
from app.services.data_table.deepagent_table_agent import (
    DeepAgentCellSpec,
    DeepAgentRowSpec,
    DeepAgentTableSpec,
    SourceMaterialRef,
    generate_data_table_from_documents,
    grounded_table_from_spec,
)


SAMPLE_MD = """\
# Speech Models Comparison

## Qwen2.5-Omni

Qwen2.5-Omni is an omni-modal speech-language model developed by Alibaba.
It supports streaming speech interaction in real time.
BLEU score on CoVoST2: 45.6.

## Whisper v3

OpenAI Whisper v3 is an open-source speech recognition model.
It does not support real-time streaming inference.
BLEU score on CoVoST2: 41.2.

## SeamlessM4T

SeamlessM4T by Meta supports multilingual speech translation.
Streaming support: partial (some endpoints only).
"""


async def main():
    settings = Settings()

    if not settings.OPENAI_API_KEY:
        print("No OPENAI_API_KEY configured — skipping LLM integration test.")
        print("Using minimal offline evidence store test instead.")
        _offline_test()
        return

    md_path = sys.argv[1] if len(sys.argv) > 1 else None
    if md_path:
        content = Path(md_path).read_text()
        doc_name = Path(md_path).name
    else:
        content = SAMPLE_MD
        doc_name = "sample.md"

    documents = [DocumentInput(name=doc_name, content=content)]
    print(f"Source documents: {len(documents)}")

    hint = "Compare speech models by architecture, streaming support, BLEU scores, and limitations."
    print(f"Hint: {hint}\n")

    data_table = await generate_data_table_from_documents(
        documents=documents,
        hint=hint,
        settings=settings,
        analyze_images=False,
        max_rows=10,
        max_columns=5,
    )

    simple = to_simple_table(data_table)
    metrics = compute_table_metrics(data_table)

    print(f"Table: {data_table.schema_.title}")
    print(f"Columns: {', '.join(h for h in simple['headers'])}")
    print(f"Rows: {metrics['row_count']}")
    print(f"Supported cell ratio: {metrics['supported_cell_ratio']:.1%}")
    print(f"Citations: {metrics['citation_count']}")
    if data_table.warnings:
        print(f"Warnings ({len(data_table.warnings)}):")
        for w in data_table.warnings:
            print(f"  - {w}")

    out_dir = Path(".")
    write_table_csv(data_table, out_dir / "data_table.csv")
    write_citations_csv(data_table, out_dir / "data_table_citations.csv")
    write_debug_json(data_table, out_dir / "data_table_debug.json")
    (out_dir / "data_table.json").write_text(
        json.dumps(to_debug_json(data_table), ensure_ascii=False, indent=2)
    )
    print("\nOutput files written:")
    print("  data_table.csv")
    print("  data_table_citations.csv")
    print("  data_table_debug.json")
    print("  data_table.json")


def _offline_test():
    spec = DeepAgentTableSpec(
        table_title="Speech Models",
        table_purpose="Compare streaming support and BLEU.",
        table_purpose_type="result_summary",
        row_grain="model",
        table_format="wide",
        headers=["Model", "Streaming", "BLEU"],
        rows=[
            DeepAgentRowSpec(
                row_label="Qwen2.5-Omni",
                cells={
                    "Model": DeepAgentCellSpec(value="Qwen2.5-Omni", status="supported", source_id="source_1", quote="Qwen2.5-Omni supports streaming"),
                    "Streaming": DeepAgentCellSpec(value="Yes", status="supported", source_id="source_1", quote="supports streaming"),
                    "BLEU": DeepAgentCellSpec(value=45.6, status="supported", source_id="source_1", quote="BLEU 45.6"),
                },
            ),
            DeepAgentRowSpec(
                row_label="Whisper v3",
                cells={
                    "Model": DeepAgentCellSpec(value="Whisper v3", status="supported", source_id="source_1", quote="Whisper v3"),
                    "Streaming": DeepAgentCellSpec(value="No", status="supported", source_id="source_1", quote="does not support streaming"),
                    "BLEU": DeepAgentCellSpec(value=41.2, status="supported", source_id="source_1", quote="BLEU 41.2"),
                },
            ),
        ],
    )
    table = grounded_table_from_spec(
        spec=spec,
        sources=[SourceMaterialRef(source_id="source_1", name="sample.md")],
        hint="Compare speech models.",
        max_rows=10,
        max_columns=5,
    )
    print(f"Rows created: {len(table.rows)}")
    print(f"Columns created: {len(table.schema_.columns)}")
    print("Offline conversion test passed.")


if __name__ == "__main__":
    asyncio.run(main())
