"""Evaluate visual evidence extraction from the active PDF index."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import time
import unicodedata

from assistant import models
from assistant.corpus import PILOTS, digest, render
from assistant.index import Index, ROOT, load, save
from assistant.pipeline import resolve
from benchmark import csv_file

CASES = ROOT / "evaluation/vision_cases.json"
PROMPT = ('Answer the question using only the supplied evidence. Extract the requested visible label, '
          'direction, number, unit or symbol meaning exactly. Use a short string with one answer, '
          'without explanation. If evidence is missing, ambiguous or unreadable, return null. '
          'Do not use background knowledge or assume unseen labels. Return JSON {"answer": string or null}.')
SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")


def normalize(answer):
    text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+", lambda m: "^" + m[0].translate(SUPERSCRIPTS), answer)
    text = unicodedata.normalize("NFKC", text).casefold().strip().rstrip(".")
    text = text.replace("×", "x").replace(",", "")
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"\s*(\^|%|/)\s*", r"\1", text)


def correct(answer, expected):
    if answer is None:
        return None in expected
    return any(normalize(answer) == normalize(value) for value in expected if value is not None)


def prepare(index, cases, output):
    index.check_sources()
    if {source["sha256"] for source in index.data["sources"]} != set(PILOTS):
        raise ValueError("Visual ground truth requires the two original pilot PDFs.")
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Duplicate visual test case ID")
    output.mkdir(parents=True, exist_ok=False)
    assets = output / "crops"
    assets.mkdir()
    prepared = []
    for case in cases:
        matches = [(page, asset) for page, asset in index.assets
                   if (page["book"], page["printed"], asset["kind"], asset["ref"]) ==
                   (case["book"], case["page"], case["kind"], case["ref"])]
        if len(matches) != 1 or not case["answers"]:
            raise ValueError(f"Invalid source or reference for {case['id']}")
        page, asset = matches[0]
        crop_file = assets / f"{page['id']}-{asset['kind']}-{asset['ref']}.png"
        if not crop_file.exists():
            render(index.folder, page, asset).save(crop_file)
        resolved, _ = resolve(index, case["question"])
        route_ok = any(p["id"] == page["id"] and a["ref"] == asset["ref"] and a["kind"] == asset["kind"]
                       for p, a in resolved)
        structured = {"caption": asset["caption"], "page_text": page["text"]}
        if "cells" in asset:
            structured["cells"] = asset["cells"]
        prepared.append(dict(case=case, page=page, asset=asset, path=crop_file,
                             text=structured, route_ok=route_ok))
    return prepared


def evaluate_one(question, expected, model, *, image=None, text=None):
    started = time.perf_counter()
    models.USAGE.set([])
    answer = None
    error = ""
    try:
        evidence = {"question": question}
        if text is not None:
            evidence["extracted_text"] = text
        result = models.ask(PROMPT, evidence, image=image, model=model)
        if "answer" not in result or not isinstance(result["answer"], (str, type(None))):
            raise ValueError("Expected JSON answer string or null")
        answer = result["answer"]
    except (models.Unavailable, ValueError, TypeError, KeyError, OSError) as exc:
        error = str(exc)
    elapsed = time.perf_counter() - started
    calls = models.USAGE.get()
    costs = [call.get("usage", {}).get("cost") for call in calls]
    return dict(answer=answer, correct=correct(answer, expected) if not error else None,
                error=error, seconds=round(elapsed, 3),
                cost_usd=sum(costs) if all(isinstance(c, (int, float)) for c in costs) else None,
                calls=calls)


def evaluate_case(prepared, model):
    from PIL import Image
    case = prepared["case"]
    with Image.open(prepared["path"]) as crop:
        vision = evaluate_one(case["question"], case["answers"], model, image=crop)
    control = evaluate_one(case["question"], case["answers"], model, text=prepared["text"])
    print(case["id"], f"image={vision['correct']} text={control['correct']}", flush=True)
    return dict(**case, pdf_page=prepared["page"]["pdf"], crop=prepared["path"].name,
                route_ok=prepared["route_ok"], vision=vision, text_control=control)


def summarize(rows):
    groups = {"all": rows, "visual facts": [r for r in rows if r["category"] not in ("table_value", "unanswerable")]}
    for category in sorted({row["category"] for row in rows}):
        groups[category] = [row for row in rows if row["category"] == category]
    summary = []
    for group, items in groups.items():
        if not items:
            continue
        record = dict(category=group, cases=len(items), routing_matches=sum(r["route_ok"] for r in items))
        for label, field in (("image", "vision"), ("text", "text_control")):
            count = Counter(row[field]["correct"] for row in items)
            record.update({f"{label}_correct": count[True], f"{label}_incorrect": count[False],
                           f"{label}_errors": count[None], f"{label}_accuracy": count[True] / len(items)})
        record["image_only_correct"] = sum(r["vision"]["correct"] is True and r["text_control"]["correct"] is False
                                           for r in items)
        record["text_only_correct"] = sum(r["text_control"]["correct"] is True and r["vision"]["correct"] is False
                                          for r in items)
        summary.append(record)
    return summary


def export(output, rows):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    summary = summarize(rows)
    details = []
    for row in rows:
        details.append(dict(case=row["id"], source=f"{row['book']} {row['kind']} {row['ref']}",
                            printed_page=row["page"], pdf_page=row["pdf_page"], category=row["category"],
                            question=row["question"], expected=" / ".join(str(a) for a in row["answers"]),
                            crop=row["crop"], route_ok=row["route_ok"],
                            image_answer=row["vision"]["answer"], image_correct=row["vision"]["correct"],
                            image_error=row["vision"]["error"], image_seconds=row["vision"]["seconds"],
                            image_cost_usd=row["vision"]["cost_usd"], text_answer=row["text_control"]["answer"],
                            text_correct=row["text_control"]["correct"], text_error=row["text_control"]["error"],
                            text_seconds=row["text_control"]["seconds"], text_cost_usd=row["text_control"]["cost_usd"]))
    csv_file(output / "summary.csv", summary)
    csv_file(output / "per_question.csv", details)
    workbook = Workbook()
    workbook.remove(workbook.active)
    for name, records in (("Summary", summary), ("Visual questions", details)):
        sheet = workbook.create_sheet(name)
        sheet.append(list(records[0]))
        for record in records:
            sheet.append(list(record.values()))
        for cells in sheet.columns:
            width = min(55, max(13, max(len(str(c.value or "")) for c in cells) + 2))
            sheet.column_dimensions[get_column_letter(cells[0].column)].width = width
            for cell in cells:
                if cell.data_type == "f":
                    cell.data_type = "s"
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                if cell.row == 1:
                    cell.font = Font(color="FFFFFF", bold=True)
                    cell.fill = PatternFill("solid", fgColor="163953")
                elif "accuracy" in str(cells[0].value):
                    cell.number_format = "0.0%"
                elif isinstance(cell.value, float):
                    cell.number_format = "0.00000"
        sheet.freeze_panes = "F2" if name == "Visual questions" else "B2"
        sheet.auto_filter.ref = sheet.dimensions
    workbook.save(output / "vision_benchmark.xlsx")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud", action="store_true", help="Run the billable vision and text-control tests")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / time.strftime("vision-%Y%m%d-%H%M%S"))
    args = parser.parse_args()
    if args.cloud and not os.getenv("OPENROUTER_API_KEY"):
        parser.error("Configure OPENROUTER_API_KEY in .env")
    index = Index(mode="bm25")
    cases = load(CASES)
    prepared = prepare(index, cases, args.output)
    manifest = dict(build=index.data["build"], model=models.VISION, cases=digest(CASES),
                    count=len(cases), sources=index.data["sources"], prompt=PROMPT,
                    image_condition="original crop and question", text_condition="question, indexed page text, caption and structured cells",
                    scoring="normalized exact match against annotated answers; null for unsupported questions")
    save(args.output / "manifest.json", manifest)
    print(f"Validated {len(prepared)} cases; {sum(p['route_ok'] for p in prepared)} route to their expected source.")
    if not args.cloud:
        print(args.output)
        return
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool, (args.output / "turns.jsonl").open("w", encoding="utf8") as stream:
        for row in pool.map(lambda item: evaluate_case(item, models.VISION), prepared):
            rows.append(row)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
    export(args.output, rows)
    print(summarize(rows)[:2], flush=True)
    print(args.output)


if __name__ == "__main__":
    main()
