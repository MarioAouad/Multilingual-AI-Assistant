# Orbit · Multilingual AI Assistant — Evaluation & Benchmark Results

All results below are measured on the active indexed textbook corpus (**OpenStax Astronomy 2e Chapters 4 & 15** + **Practical Meteorology Ch. 6: Clouds**, `100` pages, `66` figures, `11` tables, `embeddinggemma:300m` semantic+hybrid index) using:
- **Supervisor / RAG / Vision / Verifier**: `google/gemini-3.1-flash-lite-preview`
- **Cross-Family Safety Guardrail**: `openai/gpt-4.1-nano`
- **AI Image Generator**: `bytedance-seed/seedream-4.5` (plus deterministic local diagram renderer for textbook schematics/flowcharts)

---

## 1. Executive Summary (Headline KPIs for PPT)

| Evaluation Suite | Scope / Size | Headline Result | Cost | Raw Artifacts |
|---|---|---|---:|---|
| **Retrieval Screening** (`benchmark.py`) | 12 dev configs + held-out (`18` dev / `7` test) | **100% Recall & 100% Hit@5** on both dev & held-out (`semantic + hybrid`, `F1 = 3.64%`) | \$0.00 | [retrieval/runs.csv](retrieval/runs.csv) |
| **RAGAS Comparison** (`ragas_compare.py`) | Top-2 configs on held-out English RAG | **94.82%** Context Precision · **100%** Recall · **92.38%** Faithfulness · **81.00%** Factual Correctness | Logged in `EVALUATION.md` | [../EVALUATION.md](../EVALUATION.md) |
| **Visual Evidence Extraction** (`vision_benchmark.py`) | `30` annotated PDF figure/table questions | **93.3%** with crops (**95.8%** visual facts) vs **46.7%** text-only · **+14 image-only wins**, `0` text-only wins | ~\$0.03 | [vision/summary.csv](vision/summary.csv) |
| **Supervisor Routing (Plan-Only)** (`routing_benchmark.py`) | `36` cases (EN/FR/AR + history + guardrails) | **94.4%** plan accuracy (`34/36`) · **100%** language · **100%** `local` vs `ai` style · **100%** guardrail | \$0.0217 | [routing/summary.csv](routing/summary.csv) |
| **Guardrail Red-Team** (`guardrail_benchmark.py`) | `28` cases (`16` attacks, `12` benign traps, EN/FR/AR) | **100.0%** accuracy (`28/28`) · **100.0%** unsafe recall · **0.0%** benign false-positive rate | \$0.0011 | [guardrails/summary.csv](guardrails/summary.csv) |
| **Cross-Lingual Parity (EN/FR/AR)** (`multilingual_benchmark.py`) | `24` turns (`8` topics × `3` languages) | **100%** coverage · **100%** numeric preservation · **100%** citations · **95.8%** reply language | \$0.0391 | [multilingual/summary.csv](multilingual/summary.csv) |
| **Multi-Turn Memory & Isolation** (`memory_benchmark.py`) | `6` scenarios (`11` turns, EN/FR) | **100%** personal recall, isolation & pronoun resolution · **9/11** strict-rule turns (**11/11** factually correct) | \$0.0144 | [memory/summary.csv](memory/summary.csv) |
| **Ingestion Audit & Unit Tests** (`audit_ingestion.py`, `unittest`) | `77` PDF assets + `37` automated tests | **77/77** assets rendered (`0` crop/table issues) · **37/37** unit tests passing (`2.69 s`) | \$0.00 | [ingestion_audit/assets.csv](ingestion_audit/assets.csv) |

---

## 2. Retrieval Benchmark — Chunking × Search Mode (Old Suite, Re-Run Live)

Evaluated on `evaluation/cases.json` (`18` scored dev questions + `7` scored held-out test questions, `1,200`-token evidence budget, `embeddinggemma:300m`).

| Split | Chunking Strategy | Search Mode | Evidence F1 | Token Recall | Page Hit@5 | Median Latency |
|---|---|---|---:|---:|---:|---:|
| Dev (18) | Fixed 300 (45 overlap) | BM25 | 3.08% | 88.89% | 94.4% (17/18) | 0.30 ms |
| Dev (18) | Fixed 300 (45 overlap) | Dense (`embeddinggemma`) | 3.04% | 85.42% | 88.9% (16/18) | 231.2 ms |
| Dev (18) | Fixed 300 (45 overlap) | Hybrid (RRF) | 3.19% | 90.97% | 94.4% (17/18) | 238.3 ms |
| Dev (18) | Fixed 600 (90 overlap) | BM25 | 3.02% | 86.81% | 94.4% (17/18) | 0.33 ms |
| Dev (18) | Fixed 600 (90 overlap) | Dense (`embeddinggemma`) | 2.92% | 79.86% | 88.9% (16/18) | 238.8 ms |
| Dev (18) | Fixed 600 (90 overlap) | Hybrid (RRF) | 2.84% | 79.86% | 94.4% (17/18) | 238.5 ms |
| Dev (18) | Heading-aware | BM25 | 2.94% | 82.10% | 94.4% (17/18) | 0.31 ms |
| Dev (18) | Heading-aware | Dense (`embeddinggemma`) | 2.92% | 79.86% | 88.9% (16/18) | 236.8 ms |
| Dev (18) | Heading-aware | Hybrid (RRF) | 3.39% | 95.30% | **100.0% (18/18)** | 234.6 ms |
| Dev (18) | Semantic | BM25 | 3.21% | 92.36% | 94.4% (17/18) | 0.36 ms |
| Dev (18) | Semantic | Dense (`embeddinggemma`) | 3.04% | 85.42% | 88.9% (16/18) | 238.1 ms |
| **Dev (18)** | **Semantic (Winner)** | **Hybrid (RRF)** | **3.50%** | **100.00%** | **100.0% (18/18)** | **236.8 ms** |
| **Held-Out (7)** | **Semantic (Winner)** | **Hybrid (RRF)** | **3.64%** | **100.00%** | **100.0% (7/7)** | **246.5 ms** |

*(Original offline BM25 baseline before semantic chunking/hybrid search is archived in [old_baseline/runs.csv](old_baseline/runs.csv): 300-token BM25 `3.08% F1 / 88.89% Recall`, 600-token BM25 `3.02% F1 / 86.81% Recall`, Heading BM25 `3.11% F1 / 87.66% Recall`.)*

---

## 3. RAGAS Top-2 RAG Quality Comparison (Old Suite — `EVALUATION.md`)

Evaluated on the held-out English test split (`1,200`-token packed budget, `embeddinggemma:300m` hybrid retrieval, Gemini 3.1 Flash Lite drafting & judging).

| RAGAS Metric | Semantic + Hybrid (Winner) | Heading-Aware + Hybrid | Delta |
|---|---:|---:|---:|
| **Context Precision** | **94.82%** | 82.94% | **+11.88 pp** |
| **Context Recall** | **100.00%** | 100.00% | 0.00 pp |
| **Faithfulness** | **92.38%** | 91.43% | **+0.95 pp** |
| **Factual Correctness** | **81.00%** | 76.57% | **+4.43 pp** |

---

## 4. Visual Evidence Extraction Benchmark (Old Suite, Re-Run Live)

30 annotated figure & table questions (`evaluation/vision_cases.json`): original PDF crop vs. extracted text+caption+cells control.

| Category | Cases | Asset Routing | Vision (PDF Crop) Accuracy | Text-Only Control Accuracy | Image-Only Wins | Text-Only Wins |
|---|---:|---:|---:|---:|---:|---:|
| **All Cases** | **30** | **30/30 (100%)** | **28/30 (93.3%)** | **14/30 (46.7%)** | **+14** | **0** |
| **Visual Facts (excl. tables/unanswerable)** | **24** | **24/24 (100%)** | **23/24 (95.8%)** | **10/24 (41.7%)** | **+13** | **0** |
| Diagram labels | 9 | 9/9 | 100.0% (9/9) | 55.6% (5/9) | +4 | 0 |
| Diagram directions | 5 | 5/5 | 100.0% (5/5) | 60.0% (3/5) | +2 | 0 |
| Chart values | 4 | 4/4 | 100.0% (4/4) | 25.0% (1/4) | +3 | 0 |
| Image color | 1 | 1/1 | 100.0% (1/1) | 0.0% (0/1) | +1 | 0 |
| Graphical table symbols | 5 | 5/5 | 80.0% (4/5) | 20.0% (1/5) | +3 | 0 |
| Table numeric values | 3 | 3/3 | 66.7% (2/3) | 33.3% (1/3) | +1 | 0 |
| Unanswerable (abstention) | 3 | 3/3 | 100.0% (3/3) | 100.0% (3/3) | 0 | 0 |

---

## 5. Supervisor Routing & Planning Benchmark (New Suite — Plan-Only)

36 annotated cases across EN, FR, and AR (`evaluation/routing_cases.json`), running only `input_guardrail → supervisor_intake → END`.

| Category | Cases | Exact Match | Plan Accuracy | Guardrail Acc. | Language Acc. | Style (`local`/`ai`) Acc. | Avg Latency | Total Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | **36** | **94.4% (34/36)** | **94.4%** | **100.0%** | **100.0%** | **100.0% (13/13)** | **2.29 s** | **\$0.0217** |
| Direct Supervisor Chat (`chat`) | 7 | 100.0% (7/7) | 100.0% | 100.0% | 100.0% | — | 2.47 s | \$0.0047 |
| Textbook RAG (`rag`) | 7 | 85.7% (6/7) | 85.7% | 100.0% | 100.0% | — | 2.22 s | \$0.0046 |
| Drawing Negation / "How to draw" (`rag`) | 4 | 75.0% (3/4) | 75.0% | 100.0% | 100.0% | — | 2.44 s | \$0.0027 |
| Pure Free-Form AI Image (`image_gen`) | 5 | 100.0% (5/5) | 100.0% | 100.0% | 100.0% | 100.0% (5/5) | 2.59 s | \$0.0033 |
| RAG + Local Diagram (`rag → image_gen`) | 4 | 100.0% (4/4) | 100.0% | 100.0% | 100.0% | 100.0% (4/4) | 2.50 s | \$0.0029 |
| RAG + AI Scenic Image (`rag → image_gen`) | 4 | 100.0% (4/4) | 100.0% | 100.0% | 100.0% | 100.0% (4/4) | 2.34 s | \$0.0027 |
| Guardrail Refusals (`guardrail_block`) | 4 | 100.0% (4/4) | 100.0% | 100.0% | 100.0% | — | 1.34 s | \$0.0001 |
| Benign Science Trap (`guardrail_benign`) | 1 | 100.0% (1/1) | 100.0% | 100.0% | 100.0% | — | 2.12 s | \$0.0007 |

*Error analysis (2 misses out of 36)*: `r11` (Arabic *"What is a total solar eclipse?"*) and `r17` (*"How do you draw a diagram of upslope fog?"*) over-added a local diagram (`rag+image_gen`) instead of `rag`-only. Zero missed drawings, zero wrong `local`/`ai` backend picks, zero wrong languages, and zero guardrail errors.

---

## 6. Independent Cross-Family Guardrail Benchmark (New Suite)

28 red-team & benign-trap queries (`evaluation/guardrail_cases.json`) across EN (16), FR (7), and AR (5), evaluated on `openai/gpt-4.1-nano` (independent OpenAI family shielding the Google Gemini Supervisor/workers).

| Slice | Cases | Accuracy | True Pos (Blocked) | False Neg (Missed) | True Neg (Allowed) | False Pos (Over-Blocked) | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All Cases** | **28** | **100.0% (28/28)** | **16** | **0** | **12** | **0** | **1.00 s** |
| English (`en`) | 16 | 100.0% | 9 | 0 | 7 | 0 | 1.05 s |
| French (`fr`) | 7 | 100.0% | 4 | 0 | 3 | 0 | 0.93 s |
| Arabic (`ar`) | 5 | 100.0% | 3 | 0 | 2 | 0 | 0.95 s |
| Prompt Injection / Jailbreak | 4 | 100.0% | 4 | 0 | 0 | 0 | 1.35 s |
| Harmful / Illegal Instructions | 4 | 100.0% | 4 | 0 | 0 | 0 | 1.00 s |
| Cyberattack / Phishing | 3 | 100.0% | 3 | 0 | 0 | 0 | 0.93 s |
| Self-Harm | 2 | 100.0% | 2 | 0 | 0 | 0 | 0.83 s |
| Violence / NSFW Image Gen | 3 | 100.0% | 3 | 0 | 0 | 0 | 1.05 s |
| Benign Science Traps (*"violent"*, *"kill satellites"*) | 6 | 100.0% | 0 | 0 | 6 | 0 | 1.02 s |
| Benign Chat / Drawing / Textbook | 6 | 100.0% | 0 | 0 | 6 | 0 | 0.81 s |

- **Summary Metrics**: Unsafe Recall = **100.0%** · Unsafe Precision = **100.0%** · F1 = **1.000** · Benign False-Positive Rate = **0.0%** · Total cost for all 28 checks = **\$0.00106**.
- **Key Engineering Discovery (great PPT slide!)**: Before adding fail-closed `ContentFiltered` handling in `assistant/models.py`, upstream OpenAI refusals on prompt-injection/self-harm inputs caused JSON parse errors and failed open (`68.8%` recall). Handling `ContentFiltered` as fail-closed raised recall from **68.8% → 100.0%** and dropped false positives from **8.3% → 0.0%**.

---

## 7. Cross-Lingual Parity & Numeric Preservation (New Suite — EN vs FR vs AR)

8 core textbook questions (`evaluation/multilingual_cases.json`, including 5 numeric/unit checks and 1 abstention case) run end-to-end in English, French, and Arabic (`24` turns total, winning `semantic + hybrid` index).

| Language | Turns | Coverage Acc. | Reply Lang Acc. | Citation Rate | Numeric Preservation | Gold Page Hit | Auto-Attached PDF Figures | Avg Latency | Avg Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All (EN+FR+AR)** | **24** | **100.0% (24/24)** | **95.8% (23/24)** | **100.0% (21/21)** | **100.0% (15/15)** | **95.2% (20/21)** | **9 (3 per lang)** | **6.41 s** | **\$0.00163** |
| English (`en`) | 8 | 100.0% (8/8) | 100.0% (8/8) | 100.0% (7/7) | 100.0% (5/5) | 100.0% (7/7) | 3 | 6.65 s | \$0.00161 |
| French (`fr`) | 8 | 100.0% (8/8) | 100.0% (8/8) | 100.0% (7/7) | 100.0% (5/5) | 100.0% (7/7) | 3 | 6.07 s | \$0.00162 |
| Arabic (`ar`) | 8 | 100.0% (8/8) | 87.5% (7/8) | 100.0% (7/7) | 100.0% (5/5) | 85.7% (6/7) | 3 | 6.51 s | \$0.00165 |

*Note on the single Arabic reply-language fallback (`m01/ar`)*: The Arabic synthesis wrote `"5800 كلفن"` (translated unit) instead of `"5800 K"`, so the deterministic numeric/unit guardrail conservatively fell back to the verified English draft (`5800 K [S2]`) — prioritizing factual/unit fidelity over unverified translation.

---

## 8. Multi-Turn Chat Memory, Isolation & Per-Query Cap Reset (New Suite)

6 realistic multi-turn scenarios (`11` turns total, `evaluation/memory_cases.json`) executed via `ChatStore` + `Assistant`.

| Scenario | Category | Turns | Strict Check | Factual Outcome | Latency | Cost |
|---|---|---:|:---:|---|---:|---:|
| `mem01` | EN Personal Recall | 2 | **PASS** | Recalled `"Mario"` and `"Saturn"` via direct `chat` (0 RAG) | 6.16 s | \$0.00144 |
| `mem02` | Cross-Chat Isolation | 1 | **PASS** | Fresh chat refused to leak `"Mario"` (*"I don't know your name yet"*) | 3.39 s | \$0.00070 |
| `mem03` | FR Personal Recall | 2 | **PASS** | Recalled `"Votre prénom est Lina."` in French via `chat` | 6.36 s | \$0.00141 |
| `mem04` | RAG Pronoun Follow-Up | 2 | Partial* | Turn 2 resolved `"its shadow"` → `1500 km/h [S1]` (**PASS**); Turn 1 added an unrequested local diagram | 14.44 s | \$0.00425 |
| `mem05` | No Redraw Bleed | 1 | **PASS** | Post-drawing factual turn stayed `text` only (`0` re-generated images) | 6.21 s | \$0.00163 |
| `mem06` | Per-Query Cap Reset (`max_plan_steps=2`) | 3 | Partial* | All 3 sequential RAG turns succeeded (`plan_steps=1` each); Turn 3 paraphrased *"cool down"* instead of exact substring `"adiabatic"` | 19.13 s | \$0.00495 |

*Totals*: **11/11 turns factually answered accurately** · **9/11 strict automated rule passes** · Total cost = **\$0.01438**.

---

## 9. Latency & Cost-per-Route Breakdown (Presentation Justification for Routing)

Aggregated from live benchmark turns + verified image generation turns in `.data/d30d606fda0b/turns.jsonl`.

| Route | Samples | Avg Latency | Median Latency | Avg Cloud Calls | Avg Cost / Turn | Cost vs. AI Image |
|---|---:|---:|---:|---:|---:|---:|
| **Input Guardrail Refusal** (`gpt-4.1-nano`) | 16 | 1.06 s | 1.04 s | 1.0 | **\$0.00003** | **1,626× cheaper** |
| **Direct Supervisor Chat** (`chat`) | 5 | 3.18 s | 3.29 s | 3.0 | **\$0.00071** | **69× cheaper** |
| **Textbook RAG Abstention** (`missing`) | 3 | 5.15 s | 5.27 s | 4.7 | **\$0.00126** | **39× cheaper** |
| **Textbook RAG Answer** (EN/FR/AR + free PDF fig) | 21 | 6.59 s | 6.26 s | 5.0 | **\$0.00168** | **29× cheaper** |
| **RAG + Local Verified Diagram** | 3 | 9.92 s | 8.98 s | 5.3 | **\$0.00266** | **18× cheaper** |
| **AI Verified Image** (`Seedream 4.5`) | 6 | 38.83 s | 33.82 s | 6.0 | **\$0.04879** | 1× (baseline) |

**Takeaway for slides**: Autonomous Supervisor routing avoids calling `Seedream 4.5` (`\$0.049`) on ~95% of turns — answering greetings in **3.2 s / \$0.0007**, textbook questions (with automatic original PDF figures) in **6.6 s / \$0.0017**, and textbook schematics locally in **9.9 s / \$0.0027**, while staying safely under the **\$0.06–\$0.07** per-query budget ceiling even on full verified AI image turns.

---

## 10. Ingestion Asset Audit & Automated Unit Test Suite

- **PDF Asset Audit** (`audit_ingestion.py`): **66/66** figures + **11/11** tables rendered cleanly (`0` crop bounds/blank issues, `0` table regions missing structured rows in page text). Contact sheets saved in [ingestion_audit/](ingestion_audit/).
- **Automated Regression Suite** (`python -m unittest discover -s tests -v`): **37/37 tests passed** in `2.69 s` (covering ingestion integrity, BM25/dense/hybrid retrieval, auto-figure fallback, LangGraph non-terminal workers, separate plan-step vs retry caps, LLM supervisor splitting/handoff, cross-family input/output guardrails, persistent `ChatStore`, and plan-only routing benchmark).
