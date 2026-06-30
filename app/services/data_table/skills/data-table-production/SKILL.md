---
name: data-table-production
description: >-
  Turn supplied document text, source tables, and image-analysis notes into a
  grounded, report-style data table. Use whenever the data-table DeepAgent must
  inspect source material, choose the table type, synthesize rows and columns,
  and finalize the result with create_data_table.
---

# Data Table Production

Use only supplied source material and project files. Never invent facts, rows, metrics,
or citations.

PPTX output is downstream and is not the focus of this skill. This skill produces
the grounded data table that later presentation or export workflows may consume.

Keep the caller request simple. Do not require the user or API caller to provide
analysis scaffolding; derive the source summary, key findings, table plan, and
gaps from the supplied material before the final tool call.

## Deliverable Selection

- For a grounded data table, call `create_data_table`.
- For presentation, slide, deck, or `.pptx` requests, produce the best source
  table first; presentation generation belongs to the downstream PPTX workflow.
- Do not call report, document, presentation, planner, or external composition
  tools from this skill.

## Inspection Workflow

1. Read the supplied source material in the task.
2. Use the `[source_id=...]` labels in the source material as citation anchors.
3. Prepare a report-agent-style planning pass before calling any final tool:
   source summary, key findings, table plan, and gaps.
4. Identify candidate row grains, useful columns, exact reported values, and
   synthesized takeaways directly from the supplied material.
5. Preserve caveats, disagreements, missing values, and source limitations.
6. Call `create_data_table` as the final tool action.

The planning pass should stay concise and task-focused:

- Source summary: what each supplied source contributes and which `source_id`
  labels are usable for grounding.
- Key findings: the most decision-relevant facts, values, comparisons, and
  synthesized takeaways supported by the sources.
- Table plan: the chosen table type, audience, purpose, row grain, columns, and
  citation strategy.
- Gaps: missing values, weak support, conflicts, source limitations, or warnings
  that should shape null cells and table warnings.

## Table Type Selection

- Use `result_summary` when the source material compares results, measurements,
  experiments, or outcomes.
- Use `system_comparison` when the useful row grain is methods, products,
  systems, models, tools, or vendors.
- Use `concept_summary` when the sources are explanatory notes, transcripts,
  tutorials, articles, or conceptual material.
- Use `source_table_reconstruction` only when the user asks to reproduce an
  existing source table.
- Use `raw_metric_extraction` only when the user asks to extract every raw
  reported number or metric.

## Table Workflow

1. Identify the audience, user hint, and decision the table should support.
2. Choose the row grain before choosing columns.
3. Build a rich report-style table, not a thin extraction dump.
4. Start with a user-facing subject column such as Method, System, Concept,
   Item, Entity, or Scenario.
5. Keep columns adapted to the source material and the user's hint.
6. Omit internal columns such as support strength, confidence, source id,
   support status, verification, and debug fields.

For academic benchmark papers, prefer one row per method, system, or informative
experiment record, with exact numeric results copied from source tables. For
conceptual sources, prefer one row per major concept with synthesized,
source-backed explanatory cells.

Image inputs are represented as text after the API image-analysis step:
image captions, chart insights, diagram summaries, or extracted image tables.
Treat those image-analysis blocks like any other source material and cite their
`source_id` when they support a cell.

## Grounding Rules

- For exact copied values, use `status="supported"`, cite an available
  `source_id`, and include a short quote containing the copied value.
- For synthesized qualitative cells, use `status="inferred"`, cite the strongest
  available `source_id`, and include a short source phrase or close paraphrase.
- If the source material does not support a cell, use `value=null` and
  `status="not_reported"` with no citation.
- Use only source ids shown in the supplied source material.
- Include candidate rows, notes, warnings, and a concise reason when they
  clarify the final table.

## Final Tool Action

Call `create_data_table` only after the source summary, key findings, table plan,
gaps, and table design are complete. The final call must include the table title,
purpose, source_summary, key_findings, row_strategy, column_strategy,
source_gaps, purpose type, row grain, format, headers, rows, candidate rows,
warnings, and reason.
After the tool call, return only a short summary of the completed table.
