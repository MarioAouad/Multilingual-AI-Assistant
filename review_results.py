"""Manual review support. Scores come from people, never from the answer model."""
import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw

from assistant import models
from assistant.illustrate import Candidate, ECLIPSE, eclipse, flow, verify_image
from assistant.index import Index, ROOT, save
from benchmark import csv_file

FIXTURES = ROOT / "evaluation" / "verification"
PROCESS = {"title":"Formation of upslope fog",
           "labels":["Wind forces air up a slope", "Air cools adiabatically", "Upslope fog forms"],
           "relationships":["Wind-driven ascent leads to cooling and then fog. Arrows must point down."]}


def fixtures():
    FIXTURES.mkdir(exist_ok=True)
    solar = eclipse()
    missing = solar.copy()
    ImageDraw.Draw(missing).rectangle((560,345,735,404),fill="#f4f8fc")
    reversed_order = solar.copy()
    for x, w, dest in [(150,62,937),(937,62,150)]:
        reversed_order.paste(solar.crop((x-w,390,x+w,450)), (dest-w,390))
    steps = flow(PROCESS)
    backwards = steps.copy()
    backwards.paste(steps.crop((450,177,510,223)).transpose(Image.Transpose.FLIP_TOP_BOTTOM),(450,177))
    rows = []
    for name, image in [("a",solar), ("b",reversed_order), ("c",steps), ("d",missing), ("e",backwards)]:
        image.save(FIXTURES / (name+".png"))
        rows.append(dict(file=name+".png", human_verdict="", notes=""))
    if not (FIXTURES / "labels.csv").exists():
        csv_file(FIXTURES / "labels.csv", rows)
    print("Review the images and enter pass or fail in", FIXTURES / "labels.csv")


def verify():
    if not os.getenv("OPENROUTER_API_KEY"):
        raise SystemExit("Missing OPENROUTER_API_KEY")
    index = Index(mode="bm25")
    with (FIXTURES / "labels.csv").open(encoding="utf-8-sig", newline="") as stream:
        labels = list(csv.DictReader(stream))
    if len(labels) != 5 or any(r["human_verdict"] not in ("pass","fail") for r in labels):
        raise SystemExit("Complete human review before running the verification model.")
    results = []
    for name in ("a","b","c","d","e"):
        row = next(r for r in labels if r["file"] == name + ".png")
        solar = name in "abd"
        brief = ECLIPSE if solar else PROCESS
        page = index.pages["astro-27" if solar else "clouds-15"]
        image = Image.open(FIXTURES / row["file"]).convert("RGB")
        diagnostics = {}
        verdict, issues = verify_image(Candidate(name, image), brief, [dict(text=page["text"])],
                                       diagnostics=diagnostics)
        predicted, human = verdict == "pass", row["human_verdict"] == "pass"
        results.append(dict(**row, verdict=verdict, issues=str(issues),
                            failed_checks=",".join(diagnostics.get("failed_checks", [])),
                            invalid_fields=",".join(diagnostics.get("invalid_fields", [])),
                            false_accept=predicted and not human, false_reject=human and not predicted))
    csv_file(FIXTURES / "verdicts.csv", results)
    print({k:sum(r[k] for r in results) for k in ("false_accept","false_reject")})


def review(path):
    import openpyxl
    wb = openpyxl.load_workbook(path / "summary.xlsx", read_only=True, data_only=True)
    try:
        rows = list(wb["Review"].values)[1:]
    finally:
        wb.close()
    results = {}
    for i, field in enumerate(("fully_correct","citations_supported","meaning_preserved",
                                "reply_fidelity","language_correct"), 6):
        valid = ("correct","partial","incorrect") if i == 6 else ("yes","no")
        values = [str(r[i]).strip().lower() for r in rows
                  if i < len(r) and r[i] is not None and str(r[i]).strip().lower() in valid]
        results[field] = dict(rated=len(values), rate=values.count(valid[0])/len(values) if values else None)
    turns = [json.loads(line) for line in (path/"turns.jsonl").read_text(encoding="utf8").splitlines()]
    for metric in ("route_ok","original_ok","coverage_ok"):
        results[metric] = mean(t[metric] for t in turns)
    draws = [t for t in turns if t["requested"]]
    if draws:
        results["first_pass"] = mean(bool(t["approved"] and len(t["checks"]) == 1) for t in draws)
        results["final_pass"] = mean(t["approved"] for t in draws)
        accepted = sum(t["approved"] for t in draws)
        if accepted and all(t["cost_usd"] is not None for t in draws):
            results["turn_cost_per_accepted_image"] = sum(t["cost_usd"] for t in draws)/accepted
    for lang in ("en","fr"):
        hits = [t["hit5"] for t in turns if t["language"] == lang and t["hit5"] is not None]
        results[lang+"_hit5"] = mean(hits) if hits else None
    save(path / "review.json", results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--fixtures", action="store_true")
    action.add_argument("--verify", action="store_true", help="Billable verification calls")
    action.add_argument("--review", type=Path)
    args = cli.parse_args()
    if args.fixtures:
        fixtures()
    elif args.verify:
        verify()
    else:
        review(args.review)
