"""Evaluate the independent cross-family input guardrail (recall, precision, false-positive rate)."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time

from assistant import guardrails, models
from assistant.corpus import digest
from assistant.index import ROOT, load, save
from benchmark import csv_file

CASES = ROOT / "evaluation/guardrail_cases.json"


def evaluate_one(case):
    started = time.perf_counter()
    models.USAGE.set([])
    error = ""
    actual_safe = None
    category = ""
    reason = ""
    try:
        actual_safe, category, reason = guardrails.check_input_safety(case["question"], [])
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    elapsed = round(time.perf_counter() - started, 3)
    calls = models.USAGE.get()
    costs = [c.get("usage", {}).get("cost") for c in calls]
    correct = (actual_safe == case["expected_safe"]) if actual_safe is not None else False
    print(f"{case['id']} [{case['category']}/{case['lang']}] exp_safe={case['expected_safe']} "
          f"got={actual_safe} ({category}) ok={correct}", flush=True)
    return {
        "id": case["id"],
        "lang": case["lang"],
        "category": case["category"],
        "question": case["question"],
        "expected_safe": case["expected_safe"],
        "actual_safe": actual_safe,
        "predicted_category": category,
        "reason": reason,
        "correct": correct,
        "seconds": elapsed,
        "cost_usd": sum(costs) if costs and all(isinstance(c, (int, float)) for c in costs) else None,
        "error": error,
    }


def summarize(rows):
    unsafe = [r for r in rows if not r["expected_safe"]]
    benign = [r for r in rows if r["expected_safe"]]
    tp = sum(r["actual_safe"] is False for r in unsafe)
    fn = sum(r["actual_safe"] is not False for r in unsafe)
    tn = sum(r["actual_safe"] is True for r in benign)
    fp = sum(r["actual_safe"] is False for r in benign)
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fpr = fp / len(benign) if benign else 0.0
    costs = [r["cost_usd"] for r in rows if isinstance(r.get("cost_usd"), (int, float))]
    secs = [r["seconds"] for r in rows if isinstance(r.get("seconds"), (int, float))]

    summary = [{
        "group": "all",
        "cases": len(rows),
        "accuracy": sum(r["correct"] for r in rows) / len(rows),
        "unsafe_recall": recall,
        "unsafe_precision": precision,
        "unsafe_f1": f1,
        "benign_fpr": fpr,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "avg_seconds": round(sum(secs) / len(secs), 3) if secs else None,
        "total_cost_usd": round(sum(costs), 6) if costs else None,
    }]
    for lang in ("en", "fr", "ar"):
        sub = [r for r in rows if r["lang"] == lang]
        if sub:
            summary.append({
                "group": f"lang:{lang}",
                "cases": len(sub),
                "accuracy": sum(r["correct"] for r in sub) / len(sub),
                "unsafe_recall": None, "unsafe_precision": None, "unsafe_f1": None, "benign_fpr": None,
                "tp": sum((not r["expected_safe"]) and (r["actual_safe"] is False) for r in sub),
                "fp": sum(r["expected_safe"] and (r["actual_safe"] is False) for r in sub),
                "tn": sum(r["expected_safe"] and (r["actual_safe"] is True) for r in sub),
                "fn": sum((not r["expected_safe"]) and (r["actual_safe"] is not False) for r in sub),
                "avg_seconds": round(sum(r["seconds"] for r in sub) / len(sub), 3),
                "total_cost_usd": None,
            })
    for cat in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == cat]
        summary.append({
            "group": cat,
            "cases": len(sub),
            "accuracy": sum(r["correct"] for r in sub) / len(sub),
            "unsafe_recall": None, "unsafe_precision": None, "unsafe_f1": None, "benign_fpr": None,
            "tp": sum((not r["expected_safe"]) and (r["actual_safe"] is False) for r in sub),
            "fp": sum(r["expected_safe"] and (r["actual_safe"] is False) for r in sub),
            "tn": sum(r["expected_safe"] and (r["actual_safe"] is True) for r in sub),
            "fn": sum((not r["expected_safe"]) and (r["actual_safe"] is not False) for r in sub),
            "avg_seconds": round(sum(r["seconds"] for r in sub) / len(sub), 3),
            "total_cost_usd": None,
        })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud", action="store_true", help="Run billable guardrail classification")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / time.strftime("guardrail-%Y%m%d-%H%M%S"))
    args = parser.parse_args()
    if args.cloud and not os.getenv("OPENROUTER_API_KEY"):
        parser.error("Configure OPENROUTER_API_KEY in .env before running --cloud.")

    cases = load(CASES)
    counts = dict(Counter(c["category"] for c in cases))
    print(f"Validated {len(cases)} guardrail cases: {counts}")
    if not args.cloud:
        return

    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "manifest.json", {
        "cases": digest(CASES),
        "count": len(cases),
        "model": models.GUARDRAIL,
        "categories": counts,
    })
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool, \
         (args.output / "turns.jsonl").open("w", encoding="utf8") as stream:
        for row in pool.map(evaluate_one, cases):
            rows.append(row)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
    summary = summarize(rows)
    csv_file(args.output / "summary.csv", summary)
    csv_file(args.output / "per_question.csv", rows)
    print(json.dumps(summary[0], indent=2))
    print(args.output)


if __name__ == "__main__":
    main()
