# DataTableExtraction

Generate a grounded table from Markdown documents and export the result as a downloadable PPTX.

## Flow

```text
Markdown documents
  -> compose source material, including optional image-analysis blocks
  -> DeepAgent applies the data-table skill: source summary, key findings, table plan, gaps
  -> DeepAgent calls create_data_table
  -> render the table into PPTX
  -> download through /download/{token}
```

## Setup

```bash
uv sync
cp .env.example .env
uvicorn app.main:app --reload --port 8000
```

Important environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | empty | API key used by the DeepAgent table workflow |
| `OPENAI_BASE_URL` | OpenAI | Optional OpenAI-compatible endpoint |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model used by the DeepAgent table workflow and extraction |
| `MAX_TOKENS` | `-1` | Maximum completion tokens |
| `TEMPERATURE` | `0.3` | Model sampling temperature |
| `LLM_TIMEOUT_SECONDS` | `120` | LLM request timeout |
| `LLM_MAX_RETRIES` | `1` | LLM retry count |
| `DOWNLOAD_TTL_SECONDS` | `600` | PPTX download lifetime |

## API

### `POST /data-table`

Request:

```json
{
  "documents": [
    {
      "name": "results.md",
      "content": "# Results\n\n| Model | Score |\n| --- | --- |\n| A | 92.5 |"
    }
  ],
  "hint": "Summarize model results",
  "analyze_images": true,
  "max_rows": 20,
  "max_columns": 6
}
```

Each document may provide inline `content` or a server-readable `file_path`. Use `base_dir`
to resolve relative image paths.

Response:

```json
{
  "type": "data_table",
  "summary": "The source reports a compact model result table.",
  "plan": {
    "source_summary": "The source reports one model and its score.",
    "key_findings": ["Model A has a score of 92.5."],
    "row_strategy": "Use one row per model.",
    "column_strategy": "Use identifier and score columns.",
    "source_gaps": [],
    "reason": "The user asked for a concise results summary."
  },
  "table": {
    "headers": ["Model", "Score"],
    "rows": [["A", "92.5"]]
  },
  "citations": {"headers": [], "rows": []},
  "grounded_table": {},
  "metrics": {},
  "debug_trace": [],
  "warnings": [],
  "pptx": {
    "type": "download",
    "url": "/download/<token>",
    "filename": "Results.pptx"
  }
}
```

### `GET /download/{token}`

Downloads a generated PPTX while its token is valid.

## Development

```bash
uv run pytest -q
uv run ruff check app tests scripts
uv run python -m compileall -q app tests scripts
```

Useful local smoke tests:

```bash
uv run python scripts/test_data_table.py
uv run python scripts/quick_dt_test.py
```
