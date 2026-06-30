#!/usr/bin/env python
"""Quick smoke test for DeepAgent data table generation."""
import asyncio
import json
import sys
from pathlib import Path

# allow running from repo root
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import Settings
from app.models.schemas import DocumentInput
from app.services.data_table.deepagent_table_agent import generate_data_table_from_documents

DATA_DIR = Path(__file__).parent.parent / "data" / "parsed"
HINT = "Compare these memory experiment result."

async def main():
    settings = Settings()

    documents = []
    for md_file in sorted(DATA_DIR.glob("*.md")):
        print(f"Loading {md_file.name}...")
        documents.append(
            DocumentInput(name=md_file.name, file_path=str(md_file), base_dir=str(DATA_DIR))
        )

    print(f"\nTotal documents: {len(documents)}")
    print(f"Hint: {HINT}\n")

    result = await generate_data_table_from_documents(
        documents=documents,
        hint=HINT,
        settings=settings,
        analyze_images=False,
        max_rows=15,
        max_columns=7,
    )

    print(f"Columns: {[c.name for c in result.schema_.columns]}")
    print(f"Rows: {len(result.rows)}")
    print(f"Debug stages: {[t.get('stage') for t in result.debug_trace]}")

    print()
    print("=== TABLE ===")
    col_names = [c.name for c in result.schema_.columns]
    header = " | ".join(f"{n:20}" for n in col_names)
    print(header)
    print("-" * len(header))
    for row in result.rows:
        cells = []
        for col in result.schema_.columns:
            cell = row.cells.get(col.name)
            val = str(cell.value) if cell and cell.value is not None else "(none)"
            status = cell.status if cell else "?"
            cells.append(f"{val[:18]:18}({status[0]})")
        print(" | ".join(cells))

    all_cells = [c for row in result.rows for c in row.cells.values()]
    supported = sum(1 for c in all_cells if c.status == "supported")
    print(f"\nSupported: {supported}/{len(all_cells)} = {supported/max(len(all_cells),1):.0%}")

    if result.warnings:
        print("\nWarnings:")
        for w in result.warnings:
            print(f"  - {w}")

    # write debug trace
    out = Path("dt_debug.json")
    out.write_text(json.dumps(result.debug_trace, ensure_ascii=False, indent=2))
    print(f"\nDebug trace written to {out}")

if __name__ == "__main__":
    asyncio.run(main())
