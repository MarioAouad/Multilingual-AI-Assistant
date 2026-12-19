"""Compare the two highest-ranked retrieval configurations using RAGAS."""
import argparse
import asyncio
import csv
import json
import math
import os
import re
import statistics
import time
from pathlib import Path

from assistant import models
from assistant.corpus import digest
from assistant.index import BUDGET, ROOT, Index, load, save
from assistant.pipeline import PROMPT_VERSION, draft_from_model, source
from benchmark import CASES, csv_file, select

METRICS = ("context_precision", "context_recall", "faithfulness", "factual_correctness")

# RAGAS decomposes references into stand-alone factual claims. Expand the
# benchmark's short answer keys while retaining their original facts.
TEXT_REFERENCES = {
    "t01": "The Moon passes between the Sun and Earth, and its darkest shadow reaches Earth's surface.",
    "t02": "The Sun's effective temperature is 5800 K according to Table 15.1.",
    "t03": "Advection fog forms when initially unsaturated air moves over a colder surface.",
    "t04": "There are ten cloud genera. A cloud cannot belong to two genera.",
    "t05": "During a total lunar eclipse, sunlight passes through Earth's atmosphere and bends into Earth's shadow.",
    "t06": "A coronal mass ejection heats the ionosphere, which expands, increasing drag on satellites and lowering their altitude.",
    "t08": "The Sun's luminosity is 3.8 × 10²⁶ W according to Table 15.1.",
}


def top_two(run, index):
    manifest = load(run / "manifest.json")
    if manifest["build"] != index.data["build"] or manifest["questions"] != digest(CASES):
        raise ValueError("Benchmark and active index or question set differ. Run benchmark.py again.")
    with (run / "runs.csv").open(encoding="utf-8-sig", newline="") as stream:
        dev = [dict(row, f1=float(row["f1"]), median_ms=float(row["median_ms"]))
               for row in csv.DictReader(stream) if row["split"] == "dev"]
    winners = []
    for _ in range(2):
        config = select(dev)
        row = next(r for r in dev if all(r[k] == v for k, v in config.items()))
        winners.append((config, row))
        dev.remove(row)
    return winners


def evaluation_reference(case):
    # The image/drawing acceptance criteria require the separate visual audit.
    return TEXT_REFERENCES.get(case["id"], case["answer"])


def prepare_turn(index, case):
    query = case["q"]
    evidence = index.pack(index.retrieve_chunks(query, top_k=len(index.chunks)))
    sources = [dict(source(index.pages[c["page"]], c["text"]), id=f"S{i}")
               for i, c in enumerate(evidence, 1)]
    models.USAGE.set([])
    started = time.perf_counter()
    draft, coverage, _ = draft_from_model(query, sources)
    result = dict(case=case["id"], strategy=index.strategy, mode=index.mode, variant=index.variant,
                  model=index.model, question=query, reference=evaluation_reference(case),
                  draft=draft, coverage=coverage, expected_coverage=(None if case.get("draw") else
                  "missing" if not case["gold"] else "partial" if case.get("partial") else "supported"),
                  retrieved_contexts=[s["text"] for s in sources],
                  evidence_ids=[c["id"] for c in evidence],
                  generation_seconds=round(time.perf_counter() - started, 3),
                  generation_calls=models.USAGE.get())
    return result


async def score_turn(row, metrics, answerable):
    inputs = dict(user_input=row["question"], retrieved_contexts=row["retrieved_contexts"],
                  reference=row["reference"], response=re.sub(r"\[S\d+\]", "", row["draft"]).strip())
    specifications = {
        "context_precision": ("user_input", "retrieved_contexts", "reference"),
        "context_recall": ("user_input", "retrieved_contexts", "reference"),
        "faithfulness": ("user_input", "retrieved_contexts", "response"),
        "factual_correctness": ("response", "reference"),
    }
    row.update({name: None for name in METRICS})
    row["metric_errors"] = {}
    async def score_metric(name, fields):
        # Retrieval recall/precision and reference correctness have no gold fact for abstention cases.
        if not answerable and name != "faithfulness":
            return
        if name == "faithfulness" and row["coverage"] == "missing":
            return
        try:
            result = await metrics[name].ascore(**{field: inputs[field] for field in fields})
            value = float(result.value)
            if math.isfinite(value):
                row[name] = value
            else:
                row["metric_errors"][name] = "Non-finite metric result"
        except Exception as error:
            # Avoid persisting provider error payloads. The row exposes which score failed.
            row["metric_errors"][name] = type(error).__name__
    await asyncio.gather(*(score_metric(name, fields) for name, fields in specifications.items()))
    return row


def export(output, rows, winners):
    summary = []
    for config, retrieval in winners:
        matching = [row for row in rows if all(row[k] == v for k, v in config.items())]
        coverage_rated = [row for row in matching if row["expected_coverage"] is not None]
        record = dict(**config, model=retrieval["model"], development_f1=retrieval["f1"],
                      cases=len(matching), coverage_correct=sum(r["coverage"] == r["expected_coverage"] for r in coverage_rated),
                      coverage_n=len(coverage_rated))
        for metric in METRICS:
            scores = [row[metric] for row in matching if row.get(metric) is not None]
            record[metric] = statistics.mean(scores) if scores else None
            record[metric + "_n"] = len(scores)
        summary.append(record)
    columns = ("case", "strategy", "mode", "variant", "model", "question", "reference", "draft",
               "coverage", "expected_coverage", *METRICS, "generation_seconds", "metric_errors")
    per_question = [{column: json.dumps(row[column], ensure_ascii=False) if column == "metric_errors"
                     else row.get(column) for column in columns} for row in rows]
    csv_file(output / "comparison.csv", summary)
    csv_file(output / "per_question.csv", per_question)

    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    book = Workbook()
    book.remove(book.active)
    for name, data in (("Comparison", summary), ("Per question", per_question)):
        sheet = book.create_sheet(name)
        if not data:
            continue
        sheet.append(list(data[0]))
        for record in data:
            sheet.append(list(record.values()))
        for cells in sheet.columns:
            column = cells[0].column
            width = min(48, max(12, max(len(str(cell.value or "")) for cell in cells) + 2))
            sheet.column_dimensions[get_column_letter(column)].width = width
            for cell in cells:
                if cell.data_type == "f":
                    cell.data_type = "s"
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                if cell.row == 1:
                    cell.fill = PatternFill("solid", fgColor="163953")
                    cell.font = Font(bold=True, color="FFFFFF")
                elif isinstance(cell.value, float):
                    cell.number_format = "0.0000"
        sheet.freeze_panes = "D2"
        sheet.auto_filter.ref = sheet.dimensions
    book.save(output / "ragas_comparison.xlsx")


def prepare(run, output, judge_model):
    base = Index(mode="bm25")
    base.check_sources()
    winners = top_two(run, base)
    cases = [case for case in load(CASES) if case["id"].startswith("t")]
    output.mkdir(parents=True, exist_ok=False)
    save(output / "manifest.json", dict(benchmark=str(run), build=base.data["build"],
         questions=digest(CASES), judge=judge_model,
         answer_model=models.CHAT, prompt=PROMPT_VERSION, budget=BUDGET,
         configurations=[config for config, _ in winners], scope="English held-out text retrieval and drafting",
         reference_adjustments={case["id"]: evaluation_reference(case) for case in cases
                                if evaluation_reference(case) != case["answer"]}))
    with (output / "prepared.jsonl").open("w", encoding="utf8") as stream:
        for config, retrieval in winners:
            index = Index(**config)
            index.check_model()
            if index.mode != "bm25" and index.model != retrieval["model"]:
                raise ValueError("Benchmark model differs from current model configuration")
            for case in cases:
                print(f"Draft {index.strategy}/{index.mode}/{index.variant} {case['id']}", flush=True)
                row = prepare_turn(index, case)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()


async def compare(run, output, judge_model):
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import ContextPrecision, ContextRecall, Faithfulness, FactualCorrectness
    from importlib.metadata import version

    base = Index(mode="bm25")
    base.check_sources()
    winners = top_two(run, base)
    cases = {case["id"]: case for case in load(CASES) if case["id"].startswith("t")}
    manifest = load(output / "manifest.json")
    if (manifest["build"] != base.data["build"] or manifest["questions"] != digest(CASES)
            or manifest["configurations"] != [config for config, _ in winners]):
        raise ValueError("Prepared turns and current evaluation settings differ")
    prepared = [json.loads(line) for line in (output / "prepared.jsonl").read_text(encoding="utf8").splitlines()]
    if len(prepared) != len(winners) * len(cases):
        raise ValueError("The prepared evaluation has incomplete drafts")
    manifest["judge"] = judge_model
    manifest["ragas_version"] = version("ragas")
    manifest["reference_adjustments"] = {case["id"]: evaluation_reference(case) for case in cases.values()
                                          if evaluation_reference(case) != case["answer"]}
    save(output / "manifest.json", manifest)
    rows = []
    async with AsyncOpenAI(api_key=os.environ["OPENROUTER_API_KEY"],
                           base_url="https://openrouter.ai/api/v1", timeout=90, max_retries=1) as client:
        llm = llm_factory(judge_model, provider="openai", client=client, temperature=0)
        metrics = dict(context_precision=ContextPrecision(llm=llm), context_recall=ContextRecall(llm=llm),
                       faithfulness=Faithfulness(llm=llm), factual_correctness=FactualCorrectness(llm=llm))
        with (output / "turns.jsonl").open("w", encoding="utf8") as stream:
            for case in cases.values():
                paired = [row for row in prepared if row["case"] == case["id"]]
                print(f"Score both configurations: {case['id']}", flush=True)
                for row in paired:
                    row["reference"] = evaluation_reference(case)
                    if case.get("draw"):
                        row["expected_coverage"] = None
                await asyncio.gather(*(score_turn(row, metrics, bool(case["gold"])) for row in paired))
                for row in paired:
                    rows.append(row)
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    print(row["strategy"], {metric: row[metric] for metric in METRICS},
                          row["metric_errors"], flush=True)
                stream.flush()
                export(output, rows, winners)
    print(output, flush=True)
    if any(row["metric_errors"] for row in rows):
        print("Some metric requests failed. See per_question.csv for missing scores.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True, help="Directory of a completed retrieval benchmark")
    parser.add_argument("--judge-model", default=models.VERIFIER)
    parser.add_argument("--output", type=Path, default=None)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--prepare-only", action="store_true", help="Generate and save the answers before scoring")
    stage.add_argument("--score-only", action="store_true", help="Score previously prepared answers in --output")
    args = parser.parse_args()
    if not os.getenv("OPENROUTER_API_KEY"):
        parser.error("Set OPENROUTER_API_KEY in .env before running RAGAS.")
    if args.score_only and args.output is None:
        parser.error("--score-only requires --output pointing to a prepared run.")
    if args.output is None:
        args.output = ROOT / "results" / time.strftime("ragas-%Y%m%d-%H%M%S")
    if not args.score_only:
        prepare(args.benchmark, args.output, args.judge_model)
    if not args.prepare_only:
        asyncio.run(compare(args.benchmark, args.output, args.judge_model))


if __name__ == "__main__":
    main()
