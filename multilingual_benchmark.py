"""Evaluate cross-lingual parity (EN vs FR vs AR): coverage, numeric preservation, citations, and reply language."""
import argparse
import json
import os
from pathlib import Path
import re
import time

from assistant import models
from assistant.corpus import digest
from assistant.index import DATA, Index, ROOT, load, save
from assistant.pipeline import ARABIC_DIGITS, Assistant, language_of
from benchmark import csv_file

CASES = ROOT / "evaluation/multilingual_cases.json"


def _norm_digits(text):
    return (text or "").translate(ARABIC_DIGITS).replace(",", "").replace("\u00a0", "").replace(" ", "")


def check_numbers(case, answer):
    norm_ans = _norm_digits(answer).lower()
    for num in case.get("expected_numbers", []):
        if num not in norm_ans:
            return False
    any_list = case.get("expected_any") or []
    if any_list and not any(tok.lower() in (answer or "").lower() or tok in norm_ans for tok in any_list):
        return False
    return True


def check_page_hit(case, sources):
    gold = set(case.get("gold_pages") or [])
    if not gold:
        return None
    found = set()
    for s in sources or []:
        m = re.search(r"p\.\s*(\d+)", s.get("label", ""))
        if m:
            found.add(int(m[1]))
    return bool(gold & found)


def summarize(rows):
    groups = {"all": rows, "en": [r for r in rows if r["lang"] == "en"],
              "fr": [r for r in rows if r["lang"] == "fr"], "ar": [r for r in rows if r["lang"] == "ar"]}
    out = []
    for name, items in groups.items():
        if not items:
            continue
        ans_items = [r for r in items if r["expected_coverage"] == "supported"]
        num_items = [r for r in items if r["numbers_checked"]]
        page_items = [r for r in items if r["page_hit"] is not None]
        costs = [r["cost_usd"] for r in items if isinstance(r.get("cost_usd"), (int, float))]
        out.append({
            "language": name,
            "turns": len(items),
            "coverage_accuracy": sum(r["coverage_ok"] for r in items) / len(items),
            "reply_language_accuracy": sum(r["reply_lang_ok"] for r in items) / len(items),
            "citation_rate": sum(r["has_citation"] for r in ans_items) / len(ans_items) if ans_items else None,
            "numeric_preservation": sum(r["numbers_ok"] for r in num_items) / len(num_items) if num_items else None,
            "gold_page_hit_rate": sum(r["page_hit"] for r in page_items) / len(page_items) if page_items else None,
            "auto_figure_count": sum(r["auto_figure"] for r in items),
            "avg_seconds": round(sum(r["seconds"] for r in items) / len(items), 2),
            "avg_cost_usd": round(sum(costs) / len(costs), 5) if costs else None,
            "total_cost_usd": round(sum(costs), 5) if costs else None,
        })
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud", action="store_true", help="Run billable multilingual evaluation")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / time.strftime("multilingual-%Y%m%d-%H%M%S"))
    args = parser.parse_args()
    if args.cloud and not os.getenv("OPENROUTER_API_KEY"):
        parser.error("Configure OPENROUTER_API_KEY in .env before running --cloud.")

    cases = load(CASES)
    print(f"Validated {len(cases)} multilingual cases ({len(cases) * 3} EN/FR/AR turns).")
    if not args.cloud:
        return

    winner_path = DATA / (DATA / "current").read_text(encoding="ascii").strip() / "winner.json"
    selection = load(winner_path) if winner_path.exists() else {}
    idx = Index(**selection)
    idx.check_model()
    assistant = Assistant(idx, cloud=True, record=False)

    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "manifest.json", {
        "cases": digest(CASES),
        "selection": selection,
        "chat_model": models.CHAT,
        "guardrail_model": models.GUARDRAIL,
    })
    rows = []
    with (args.output / "turns.jsonl").open("w", encoding="utf8") as stream:
        for case in cases:
            for lang in ("en", "fr", "ar"):
                q = case[lang]
                r = assistant.answer(q)
                ans = r.get("answer", "")
                detected = language_of(ans) if ans else ""
                nums_checked = bool(case.get("expected_numbers") or case.get("expected_any"))
                row = {
                    "id": case["id"],
                    "topic": case["topic"],
                    "lang": lang,
                    "question": q,
                    "expected_coverage": case["expected_coverage"],
                    "actual_coverage": r["coverage"],
                    "coverage_ok": r["coverage"] == case["expected_coverage"],
                    "detected_reply_lang": detected,
                    "reply_lang_ok": detected == lang,
                    "has_citation": bool(re.search(r"\[S\d+\]", ans)),
                    "numbers_checked": nums_checked,
                    "numbers_ok": check_numbers(case, ans) if nums_checked else None,
                    "page_hit": check_page_hit(case, r.get("sources")),
                    "auto_figure": any(im.get("auto") for im in r.get("images", [])),
                    "seconds": r["timing"]["total"],
                    "calls": len(r.get("calls", [])),
                    "cost_usd": r.get("cost_usd"),
                    "answer": ans,
                }
                rows.append(row)
                print(f"{case['id']}/{lang}: cov={row['actual_coverage']} lang_ok={row['reply_lang_ok']} "
                      f"num_ok={row['numbers_ok']} page={row['page_hit']} fig={row['auto_figure']}", flush=True)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
    summary = summarize(rows)
    csv_file(args.output / "summary.csv", summary)
    csv_file(args.output / "per_question.csv", rows)
    print(json.dumps(summary, indent=2))
    print(args.output)


if __name__ == "__main__":
    main()
