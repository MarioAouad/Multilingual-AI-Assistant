# `tests+results` Folder Index

Clean archive of all evaluation outputs (both original RAG/Vision/Ingestion suites and new Agentic/Guardrail/Multilingual/Memory suites), summarized into slide-ready Markdown tables in **[PRESENTATION_RESULTS.md](PRESENTATION_RESULTS.md)**.

| Folder / File | Contents |
|---|---|
| [PRESENTATION_RESULTS.md](PRESENTATION_RESULTS.md) | Master PPT-ready report with clean Markdown tables across all 9 evaluations |
| [cost_latency_by_route.json](cost_latency_by_route.json) | Aggregated latency & USD cost per Supervisor route |
| [retrieval/](retrieval/) | Live 12-config dev + held-out retrieval runs (`embeddinggemma:300m` BM25/Dense/Hybrid) |
| [old_baseline/](old_baseline/) | Archived initial BM25-only baseline (`runs.csv`, `per_question.jsonl`, `summary.xlsx`) |
| [vision/](vision/) | Live 30-case PDF crop vision vs. text-only control (`summary.csv`, `per_question.csv`, `vision_benchmark.xlsx`, crops) |
| [routing/](routing/) | Live 36-case plan-only Supervisor routing benchmark (`summary.csv`, `per_question.csv`, `routing_benchmark.xlsx`) |
| [guardrails/](guardrails/) | Live 28-case EN/FR/AR cross-family red-team & benign-trap benchmark (`summary.csv`, `per_question.csv`) |
| [multilingual/](multilingual/) | Live 24-turn EN vs FR vs AR parity & numeric preservation benchmark (`summary.csv`, `per_question.csv`) |
| [memory/](memory/) | Live 6-scenario / 11-turn multi-turn memory, isolation & cap-reset benchmark (`summary.csv`, `per_turn.csv`) |
| [ingestion_audit/](ingestion_audit/) | 66 figures + 11 tables audit (`assets.csv` + rendered contact sheet PNGs) |
