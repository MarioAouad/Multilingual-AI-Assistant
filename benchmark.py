"""Offline retrieval screening and opt-in OpenRouter evaluation."""
import argparse
import csv
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np

from assistant import models
from assistant.corpus import PILOTS, digest
from assistant.index import ROOT, Index, TOKEN, load, save
from assistant.pipeline import Assistant, PROMPT_VERSION

CASES = ROOT / "evaluation/cases.json"


def gold_tokens(index, case):
    positions = set()
    for number, phrase in case["gold"]:
        page = next(p for p in index.pages.values() if p["printed"] == number)
        words = TOKEN.findall(page["text"])
        target = TOKEN.findall(phrase)
        hits = [i for i, w in enumerate(words) if w == target[0] and words[i:i+len(target)] == target]
        if len(hits) != 1:
            raise ValueError(f"Check annotation for {case['id']} on p. {number}")
        positions.update((page["id"], i) for i in range(hits[0], hits[0]+len(target)))
    return positions


def score(index, case, query=None):
    gold = gold_tokens(index, case)
    start = time.perf_counter()
    ranked = index.retrieve_chunks(query or case["q"], top_k=len(index.chunks))
    packed = index.pack(ranked)
    ms = 1000 * (time.perf_counter() - start)
    retained = {(s["page"], i) for s in packed for i in range(s["start"], s["end"])}
    overlap = len(gold & retained)
    pages = {c["page"] for c in ranked[:5]}
    hit = bool(pages & {p for p, _ in gold})
    return dict(id=case["id"], query=query or case["q"], language="en", reply_language="en",
                ranked=[s["id"] for s in ranked[:20]], retained=[s["id"] for s in packed],
                tokens=len(retained), gold=len(gold), recovered=overlap,
                precision=overlap/max(len(retained), 1) if gold else None,
                recall=overlap/len(gold) if gold else None,
                f1=2*overlap/(len(retained)+len(gold)) if gold else None,
                hit5=int(hit) if gold else None, ms=ms, route="retrieval",
                failure="unscored" if not gold else "page miss" if not hit else
                        "incomplete evidence" if overlap < len(gold) else "")


def run(idx, cases, split, records):
    config = dict(strategy=idx.strategy, mode=idx.mode, variant=idx.variant)
    rows = [dict(**score(idx, c), split=split, **config) for c in cases]
    records.extend(rows)
    ms = [r["ms"] for r in rows]
    rated = [r for r in rows if r["gold"]]
    metrics = {k: statistics.mean(r[k] for r in rated) for k in ("f1", "precision", "recall", "hit5")}
    print(split, config, "F1", round(metrics["f1"], 5), "Hit@5", round(metrics["hit5"], 3))
    return dict(**config, split=split, scored=len(rated), **metrics, median_ms=statistics.median(ms),
                p95_ms=float(np.percentile(ms, 95)), build=idx.data["build"],
                model=idx.model if idx.mode != "bm25" else "", prompt=PROMPT_VERSION,
                index_s=idx.data["seconds"], cost_usd=0)


def select(rows):
    # Break ties within 0.0001 absolute F1 using median latency.
    best = max(row["f1"] for row in rows)
    winner = min((r for r in rows if best-r["f1"] <= .0001), key=lambda r:r["median_ms"])
    return {k:winner[k] for k in ("strategy","mode","variant")}


def csv_file(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def evaluate_turns(index, cases, output, style):
    assistant = Assistant(index, cloud=True, record=False)
    rows = []
    for case in cases:
        for lang in ("en", "fr"):
            if lang == "fr" and not case.get("fr"):
                continue
            result = assistant.answer(case["q"] if lang == "en" else case["fr"], language=lang, style=style)
            for i, item in enumerate(result.pop("images")):
                import base64
                file = f"{case['id']}-{lang}-{i}.png"
                (output / file).write_bytes(base64.b64decode(item["data"]))
                result.setdefault("assets", []).append(file)
            expected = "missing" if not case["gold"] else "partial" if case.get("partial") else "supported"
            route = "figure" if case.get("figure") else "table" if case.get("table") else "text"
            if case.get("draw"):
                route = "illustration" if route == "text" else route + "+illustration"
            got = result["original_ids"]
            crop = any(x.endswith("Figure " + case["figure"]) for x in got) if case.get("figure") else not got
            result.update(id=case["id"], expected=case["answer"], coverage_ok=expected == result["coverage"],
                          route_ok=result["route"] == route, original_ok=crop,
                          hit5=score(index, case, result["query"])["hit5"] if result["query"] else None,
                          approved=result["verification"] == "pass", requested=bool(case.get("draw")))
            rows.append(result)
            with (output / "turns.jsonl").open("a", encoding="utf8") as f:
                f.write(json.dumps(result, ensure_ascii=False)+"\n")
    return rows


def workbook(output, runs, records, turns):
    """Portable Excel export for the user's Python CLI."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    book = Workbook()
    book.remove(book.active)

    def sheet(name, headers, rows):
        tab = book.create_sheet(name)
        tab.append(headers)
        for row in rows:
            tab.append(row)
        for i, cells in enumerate(tab.columns, 1):
            width = min(63, max(14, max(len(str(c.value or "")) for c in cells)+3))
            tab.column_dimensions[get_column_letter(i)].width = width
            for cell in cells:
                if cell.data_type == "f":
                    cell.data_type = "s"  # Model output is always inert text.
                if cell.row == 1:
                    cell.fill = PatternFill("solid", fgColor="163953")
                    cell.font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
                elif cell.row % 2 == 0:
                    cell.fill = PatternFill("solid", fgColor="EBF4F7")
                if isinstance(cell.value, float):
                    cell.number_format = "0.00000"
                cell.alignment = Alignment(wrap_text=True, vertical="center")
        tab.freeze_panes = "B2"
        tab.auto_filter.ref = tab.dimensions
        tab.row_dimensions[1].height = 30
        tab.sheet_view.showGridLines = False
        return tab

    sheet("Retrieval", list(runs[0]), [list(r.values()) for r in runs])
    fields = ("id","split","strategy","mode","variant","tokens","gold","recovered","f1","hit5","failure","query")
    sheet("Evidence", fields, [[r[k] for k in fields] for r in records])
    if turns:
        sheet("Routing", ["Case","Language","Route","Route correct","Crop correct","Coverage correct","Hit@5"],
              [[t["id"],t["language"],t["route"],t["route_ok"],t["original_ok"],t["coverage_ok"],t["hit5"]] for t in turns])
        sheet("Vision", ["Case","Language","Originals","Requested","Generated","Verified","Attempts","Seconds","Cost USD"],
              [[t["id"],t["language"],str(t["original_ids"]),t["requested"],t["generation"],t["verification"],
                len(t.get("checks",[])),t["timing"]["total"],t["cost_usd"]] for t in turns])
        sheet("Review", ["Case","Language","English query","Reference answer","Draft","Reply","Accuracy","Citations supported",
                         "Meaning preserved","Reply fidelity","Language correct"],
              [[t["id"],t["language"],t["query"],t["expected"],t["draft"],t["answer"]] for t in turns])
    book.save(output / "summary.xlsx")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sparse", action="store_true", help="Smoke test BM25 only. No held-out selection.")
    parser.add_argument("--end-to-end", action="store_true", help="Use the frozen winner. Billable OpenRouter calls.")
    parser.add_argument("--ai", action="store_true", help="Use billable free-form images in end-to-end tests.")
    args = parser.parse_args()
    if args.end_to_end and (args.sparse or not os.getenv("OPENROUTER_API_KEY")):
        parser.error("End-to-end requires a full run and OPENROUTER_API_KEY.")
    base = Index(mode="bm25")
    base.check_sources()
    if {s["sha256"] for s in base.data["sources"]} != set(PILOTS):
        parser.error("Gold labels require the two unchanged pilot PDFs.")
    cases = load(CASES)
    dev = [c for c in cases if c["id"].startswith("d")]
    test = [c for c in cases if c["id"].startswith("t")]
    frozen = base.folder / "winner.json"
    selection = load(frozen) if args.end_to_end and frozen.exists() else None
    need_ollama = (not args.sparse) and (not args.end_to_end or (selection and selection.get("mode") != "bm25"))
    versions = models.versions() if need_ollama else {}
    if not args.sparse and not args.end_to_end and (
            base.data["model"] != models.A or models.A not in versions
            or versions[models.A] != base.data["versions"].get(models.A)):
        parser.error("Rebuild with python app.py ingest using the current model A.")
    output = ROOT / "results" / time.strftime("%Y%m%d-%H%M%S")
    output.mkdir(parents=True)
    runs, records, turns = [], [], []
    metadata = dict(build=base.data["build"], sources=base.data["sources"], models=versions,
                    questions=digest(CASES), prompt=PROMPT_VERSION, chat=models.CHAT, vision=models.VISION,
                    verifier=models.VERIFIER, image=models.IMAGE, budget=1200)
    if args.end_to_end:
        if selection is None:
            parser.error("Run python benchmark.py to freeze a winner first.")
        if load(base.folder / "benchmark.json")["questions"] != metadata["questions"]:
            parser.error("Questions changed since selection.")
        idx = Index(**selection)
        idx.check_model()
        runs.append(run(idx, test, "held-out", records))
        turns = evaluate_turns(idx, test, output, "ai" if args.ai else "local")
    else:
        if not args.sparse and models.B not in versions:
            parser.error(f"Model B is missing. Run ollama pull {models.B}")
        for strategy in base.data["counts"]:
            for mode in (["bm25"] if args.sparse else ["bm25","semantic","hybrid"]):
                runs.append(run(Index(strategy=strategy, mode=mode), dev, "dev", records))
        if not args.sparse:
            config = select([r for r in runs if r["mode"] != "bm25"])
            chunks = load(base.folder / (config["strategy"] + ".json"))
            start = time.perf_counter()
            np.save(base.folder / (config["strategy"] + "-B.npy"),
                    models.embed([c["text"] for c in chunks], models.B))
            metadata["model_a"] = models.A
            metadata["model_b"] = models.B
            metadata["b_index_s"] = time.perf_counter() - start
            config["variant"] = "B"
            save(base.folder / "benchmark.json", metadata)
            runs.append(run(Index(**config), dev, "dev", records))
            selection = select(runs)
            metadata["winner"] = selection
            save(frozen, selection)
            save(base.folder / "benchmark.json", metadata)
            runs.append(run(Index(**selection), test, "held-out", records))
    metadata["index_bytes"] = sum(p.stat().st_size for p in base.folder.iterdir() if p.suffix in (".json",".npy"))
    save(output / "manifest.json", metadata)
    csv_file(output / "runs.csv", runs)
    with (output / "per_question.jsonl").open("w", encoding="utf8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False)+"\n")
    workbook(output, runs, records, turns)
    print(output)


if __name__ == "__main__":
    main()
