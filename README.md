# Orbit · Multilingual textbook assistant

Ask a question in English or French, inspect a cited passage and open the original PDF on the correct page. The two pilot PDFs live in [data/pdfs/](data/pdfs/). The app runs on your Windows PC.

**[Start with the Windows setup guide](SETUP.md)** for installation commands and the purpose of each component. **[Read the design review and evaluation instructions](EVALUATION.md)** before reporting results.

## Quick start

With Git and Python 3.12 available, run these commands in PowerShell to try the offline assistant.

```powershell
git clone https://github.com/MarioAouad/Multilingual-AI-Assistant.git
Set-Location Multilingual-AI-Assistant
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py check
.\.venv\Scripts\python.exe app.py ingest --sparse
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe app.py serve
```

Open [the local app](http://127.0.0.1:8765) and try *Show Figure 4.22*. For multilingual answers, complete steps 5–7 in [SETUP.md](SETUP.md). Create a local `.env` from [.env.example](.env.example) if it is missing and fill in `OPENROUTER_API_KEY`. Keep the key private.

## Pilot sources

- OpenStax, *Astronomy 2e*, chapters 4 and 15. The supplied extract preserves the original printed page numbers.
- Roland Stull, *Practical Meteorology*, chapter 6, “Clouds”, version 1.02b. See the [author’s textbook page](https://www.eoas.ubc.ca/books/Practical_Meteorology/) and the license notice in the PDF.

The repository includes these two source files so that the tests and [offline baseline](evaluation/baseline/) can be reproduced. Preserve their author credits and source notices.

## How a turn works

1. The server detects English, French or Arabic with simple language rules. You can override both the question and reply language. French is the main translation test language.
2. OpenRouter translates non-English questions. English questions pass through. The local search engine ranks text using BM25, dense similarity or reciprocal rank fusion. It keeps up to 1,200 unique source tokens.
3. A figure or table request can add the actual source region or structured cells. The browser links to the saved PDF snapshot. Figure 4.22 opens PDF page 27, printed page 125.
4. The cloud model inspects requested figures, evaluates coverage and writes an English answer. Code rejects unknown citation IDs. An optional translation must retain the citation sequence, numbers and recognized units.
5. Explicit drawing requests use a local schematic or, if selected, an OpenRouter image model. A separate vision call checks each candidate against the brief and sources. An unreadable or failed candidate stays out of the answer. The original crop remains available.
6. Without cloud mode the app can search English source text, show original figures and open pages. It labels excerpts as unverified. Each question is independent.

## Example questions

- Show Figure 4.22 and explain the shadows.
- Montre la figure 6.3 et explique comment se forment ces nuages.
- Quelle est la température effective du Soleil selon le tableau 15.1 ?
- Show Figure 4.22 and draw a new diagram of a total solar eclipse.
- What was the cloud cover over Beirut at noon yesterday?

## Project map

| File | Purpose |
|---|---|
| `data/pdfs/` | Input folder for the English RAG corpus |
| `assistant/config.py` and `.env.example` | Project paths and optional local configuration |
| `app.py` and `web/` | Loopback HTTP server and browser interface |
| `assistant/corpus.py` | Column-aware PDF extraction, figure boxes, tables and printed page numbers |
| `assistant/index.py` | Versioned snapshots, chunking, embeddings, BM25 and evidence packing |
| `assistant/models.py` | Local Ollama embedding endpoint and server-side OpenRouter calls |
| `assistant/pipeline.py` | Language handling, routing, citations and per-turn logs |
| `assistant/illustrate.py` | Eclipse and process diagrams, optional image API and verification |
| `evaluation/`, `benchmark.py`, `review_results.py` | Labeled cases, retrieval comparison, end-to-end testing and independent review |
| `tests/test_project.py` | Offline regression tests |

## Privacy and operation

The server listens on `127.0.0.1`. It has no user accounts and is intended for a single local user. Keep it off public networks. Explicit `--cloud` mode sends questions, selected text, table rows, relevant image crops and candidate diagrams to OpenRouter and its selected providers. The application sends no PDF files or embeddings to the cloud. A local diagram still needs cloud verification. Payment depends on the models, provider and account.

The local `.data/current` pointer selects a snapshot with copies of the PDFs, page metadata, chunks and vectors. Turn logs in `.data/<build>/turns.jsonl` include questions, sources, drafts, replies, routes, image IDs, timing and reported usage. Use `--no-log` to disable turn logs. Benchmark exports can also contain excerpts and generated images. Git ignores new PDFs, local snapshots, logs, new runs under `results/`, virtual environments and environment files.

Place source PDFs directly inside `data/pdfs/`. To use another collection, run `app.py ingest --directory "C:\path\to\pdfs"` with your virtual environment's Python. Rebuild after changing the collection and restart the server. The benchmark expects the two original files. No installation, download or cloud call happens automatically on import.
