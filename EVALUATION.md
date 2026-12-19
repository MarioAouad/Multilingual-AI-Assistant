# Design review and evaluation

## Corrections to the draft

1. **Separate solar properties from composition.** OpenStax Table 15.1 spans printed pages 502–503. It gives an effective temperature of 5800 K and luminosity of 3.8 × 10²⁶ W. Table 15.2 on printed page 504 gives elemental abundances. The hydrogen row reports 92.0% by atom count and 73.4% by mass. Score these as distinct questions.
2. **Keep two page numbers.** Figure 4.22 is on printed page 125 and PDF page 27. The second chapter jumps from printed page 138 to 501. A single offset would misdirect citations. Figure 6.3 is a vector drawing on printed page 161, PDF page 3. Rendering the page region preserves its labels.
3. **Evidence F1 is sensitive to the budget.** If 20 tokens are relevant and 1,200 are selected, even perfect recall gives an F1 of only 40/1,220, about 3.28%. With a full budget, F1 for each question depends only on how many gold tokens were recovered. It cannot distinguish an early correct passage from a late one within the same budget. Keep the requested primary metric, report recall and page Hit@5 alongside it, and optionally rerun at smaller budgets in a separate experiment.
4. **A valid citation ID is a structural check.** A reviewer must still read the linked passage for factual entailment and verify that numbers, units and negation survive translation. A separate verifier prompt on the same vision model can repeat the same error. Consider a different `VERIFY_MODEL` and use the human-labeled challenge set.
5. **Keep evaluation independent.** The starter keys were drafted against the actual PDFs. Review them, their French translations and the split before freezing them for academic use. Eight test cases cannot support broad conclusions. Add independent questions, especially unanswerable, multi-document and visual ones. Avoid placing paraphrases or translated variants across splits.

## Measured offline baseline

On the two supplied PDFs the extraction produced 100 page records, 66 figure regions and 11 table regions, including continuations. The two header-only pages are excluded from chunking. This baseline used no embeddings, language models or paid services.

| BM25 chunks | Chunks | Evidence F1 | Recall | Page Hit@5 |
|---|---:|---:|---:|---:|
| 300 with 45 overlap | 278 | 3.08% | 88.89% | 17/18 |
| 600 with 90 overlap | 153 | 3.02% | 86.81% | 17/18 |
| Heading-aware | 268 | 3.11% | 87.66% | 16/18 |

Each row ran on the same 20 development cases. The two abstention cases are excluded from retrieval averages. Page Hit@5 means at least one gold page appears in the first five ranked chunks. It can overstate coverage for a question that needs multiple pages. These results do not establish an answer accuracy or a winning model.

## Repeatable runs

Run from the project folder after [setup](SETUP.md). Each run writes a time-stamped folder in `results`.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe benchmark.py --sparse
```

The benchmark reads `evaluation/cases.json`. Gold spans use actual printed pages and uniquely matching text. They are independent of chunk IDs. The tokenizer in `assistant/index.py` counts words, numeric expressions and punctuation. The 1,200-token budget uses these tokens consistently across runs. API billing uses the provider's own token accounting. The retrieval screen excludes figure pixels and separate table attachments. They are checked end to end.

```powershell
.\.venv\Scripts\python.exe benchmark.py
.\.venv\Scripts\python.exe app.py serve --cloud --winner
```

The full local comparison requires both embedding downloads and a full index. It evaluates four segmentations against BM25, cosine ranking and reciprocal rank fusion. It reruns the best dense or hybrid configuration with model B on exactly the same chunks. The highest development F1 wins, with median latency breaking ties within 0.0001 absolute F1. It saves the selection before running the separate held-out set. BM25 can win. Without `--winner` the full server uses 300-token hybrid search.

Files include `manifest.json` for source hashes and model versions, `runs.csv` for aggregate retrieval scores, `per_question.jsonl` for ranked and retained spans and `summary.xlsx` for the comparison. Compare latency on the same hardware with the models warmed up. Index time for A covers the full shared build, including PDF extraction and all four strategies. B's additional vector build time is in the manifest.

## Paid end-to-end test and human review

Stop the server with Ctrl+C. Set the OpenRouter key as in step 7. This next command sends the eight held-out English questions and their available French pairs through the selected configuration. It incurs cloud charges. Optionally append `--ai` to enable paid image generation for drawing requests.

```powershell
.\.venv\Scripts\python.exe benchmark.py --end-to-end
```

Check `turns.jsonl`, attached PNGs and the **Routing**, **Vision** and **Review** tabs of the new workbook. Compare each translated query with its English counterpart. In **Review**, enter `correct`, `partial` or `incorrect` for English draft accuracy, and `yes` or `no` for citation support, input meaning preservation, reply fidelity and language match. Leave inapplicable or unreviewed cells blank. Save and close the workbook. Run this from the same PowerShell window, before creating another results folder.

```powershell
$run = Get-ChildItem .\results -Directory | Sort-Object Name -Descending | Select-Object -First 1
.\.venv\Scripts\python.exe review_results.py --review $run.FullName
```

The script reports denominators for human scores and writes `review.json`. Report API failures separately from incorrect answers. The cost per accepted image includes the whole turn and unsuccessful drawing requests. Costs remain unknown when the provider omits usage.

## Independent image verification

Five test images are in `evaluation/verification`. They include deliberate errors and must stay out of the assistant's published answers. Review solar images against p. 125 and upslope fog against p. 173. Check names, order, direction, shadow placement and legibility. Enter `pass` or `fail` in `labels.csv` under `human_verdict` for every image, then save the CSV. The following command makes five billed vision requests and records false accepts and false rejects in `verdicts.csv`.

```powershell
.\.venv\Scripts\python.exe review_results.py --verify
```

## Boundaries

- Layout rules and printed-page mappings are tied to the hashes of these two files. New PDFs get generic text extraction and physical page numbering. Inspect new layouts and add mappings before relying on citations. Scanned pages require separate OCR. The vision prompt reads figure labels, with no standalone OCR service.
- Language detection uses simple rules with manual overrides. English and French are the focus. Arabic input is supported on a best-effort basis. Description matching uses caption keywords and may require an explicit figure number. Each turn handles one named figure or table.
- The local renderer supports a total solar eclipse and short process diagrams. Other scenes require the AI image option. A failed deterministic eclipse check omits the image immediately because repeating identical geometry cannot correct it. Repairable flow diagrams and AI images allow one retry.
- Tests replace cloud calls and embedding vectors with test doubles. Live French accuracy, dense retrieval quality, cloud costs and independent image verification must be measured with real models and human judgments.
