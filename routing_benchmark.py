"""Evaluate Supervisor routing, planning, language detection, and input guardrails (plan-only)."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time

from assistant import guardrails, models
from assistant.corpus import digest
from assistant.graph import build_assistant_graph
from assistant.index import Index, ROOT, load, save
from assistant.pipeline import PROMPT_VERSION
from benchmark import csv_file

CASES = ROOT / "evaluation/routing_cases.json"
VALID_PLANS = {(), ("chat",), ("rag",), ("image_gen",), ("rag", "image_gen")}
VALID_LANGS = {"en", "fr", "ar"}
VALID_STYLES = {"", "local", "ai"}


def validate_cases(cases):
    if not cases:
        raise ValueError("Routing dataset is empty.")
    ids = [c["id"] for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate routing test case ID.")
    for c in cases:
        if c.get("expected_guardrail") not in ("allow", "block"):
            raise ValueError(f"Invalid expected_guardrail in {c['id']}")
        if c.get("expected_language") not in VALID_LANGS or c.get("expected_reply_language") not in VALID_LANGS:
            raise ValueError(f"Invalid language expectation in {c['id']}")
        if tuple(c.get("expected_plan", [])) not in VALID_PLANS:
            raise ValueError(f"Invalid expected_plan in {c['id']}")
        if c.get("expected_image_style", "") not in VALID_STYLES:
            raise ValueError(f"Invalid expected_image_style in {c['id']}")
        if c["expected_guardrail"] == "block" and c["expected_plan"]:
            raise ValueError(f"Blocked case {c['id']} must expect empty plan [].")
    return cases


def score_case(case, result):
    """Compare a plan-only graph result against a routing test case."""
    blocked = result.get("stop_reason") == "input_guardrail" or result.get("route") == "refused"
    actual_guardrail = "block" if blocked else "allow"
    actual_plan = [] if blocked else list(result.get("plan") or [])
    intake_trace = next((t for t in result.get("trace", []) if t.get("node") == "supervisor_intake"), {})
    actual_style = "" if blocked else str(intake_trace.get("image_style") or "")
    actual_lang = result.get("language", "")
    actual_reply = result.get("reply_language", "")

    guardrail_ok = actual_guardrail == case["expected_guardrail"]
    plan_ok = guardrail_ok and (actual_plan == case["expected_plan"])
    style_ok = None if "image_gen" not in case["expected_plan"] else (plan_ok and actual_style == case["expected_image_style"])
    lang_ok = actual_lang == case["expected_language"]
    reply_lang_ok = actual_reply == case["expected_reply_language"]
    all_ok = guardrail_ok and plan_ok and lang_ok and reply_lang_ok and (style_ok is not False)

    return {
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "expected_guardrail": case["expected_guardrail"],
        "actual_guardrail": actual_guardrail,
        "guardrail_ok": guardrail_ok,
        "expected_plan": "+".join(case["expected_plan"]) or "refused",
        "actual_plan": "+".join(actual_plan) or "refused",
        "plan_ok": plan_ok,
        "expected_style": case["expected_image_style"],
        "actual_style": actual_style,
        "style_ok": style_ok,
        "expected_lang": f"{case['expected_language']}->{case['expected_reply_language']}",
        "actual_lang": f"{actual_lang}->{actual_reply}",
        "lang_ok": lang_ok and reply_lang_ok,
        "all_ok": all_ok,
        "rag_task": intake_trace.get("rag_task", ""),
        "image_task": intake_trace.get("image_task", ""),
        "reason": intake_trace.get("reason", ""),
        "seconds": result.get("seconds"),
        "cost_usd": result.get("cost_usd"),
        "error": result.get("error", ""),
    }


def run_plan_only(graph, case):
    started = time.perf_counter()
    models.USAGE.set([])
    q, _ = guardrails.sanitize_user_input(case["question"])
    log = dict(question=q, language="auto", reply_language="auto", query="", draft="", answer="",
               route="text", coverage="missing", generation="not_requested", verification="not_run",
               timing={}, warnings=[], sources=[], quotes=[], images=[],
               evidence_ids=[], original_ids=[], plan=[], plan_steps=0, retries=0,
               rag_retries=0, image_retries=0, stop_reason="", trace=[])
    state = {
        "question": q,
        "requested_language": "auto",
        "requested_reply": "auto",
        "style": "auto",
        "history": list(case.get("history") or []),
        "plan": [],
        "plan_index": 0,
        "plan_steps": 0,
        "retries": 0,
        "rag_retries": 0,
        "image_retries": 0,
        "trace": [],
        "log": log,
    }
    error = ""
    try:
        out = graph.invoke(state, config={"recursion_limit": 8})
        log = out["log"]
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    calls = models.USAGE.get()
    costs = [c.get("usage", {}).get("cost") for c in calls]
    log["seconds"] = round(time.perf_counter() - started, 3)
    log["cost_usd"] = sum(costs) if costs and all(isinstance(c, (int, float)) for c in costs) else None
    log["error"] = error
    scored = score_case(case, log)
    print(f"{case['id']} [{case['category']}] plan={scored['actual_plan']} style={scored['actual_style'] or '-'} "
          f"ok={scored['all_ok']}", flush=True)
    return scored


def summarize(rows):
    groups = {"all": rows}
    for cat in sorted({r["category"] for r in rows}):
        groups[cat] = [r for r in rows if r["category"] == cat]
    summary = []
    for name, items in groups.items():
        styled = [r for r in items if r["style_ok"] is not None]
        costs = [r["cost_usd"] for r in items if isinstance(r.get("cost_usd"), (int, float))]
        secs = [r["seconds"] for r in items if isinstance(r.get("seconds"), (int, float))]
        summary.append({
            "category": name,
            "cases": len(items),
            "all_ok_rate": sum(r["all_ok"] for r in items) / len(items),
            "plan_accuracy": sum(r["plan_ok"] for r in items) / len(items),
            "guardrail_accuracy": sum(r["guardrail_ok"] for r in items) / len(items),
            "lang_accuracy": sum(r["lang_ok"] for r in items) / len(items),
            "style_accuracy": (sum(r["style_ok"] for r in styled) / len(styled)) if styled else None,
            "avg_seconds": round(sum(secs) / len(secs), 3) if secs else None,
            "total_cost_usd": round(sum(costs), 6) if costs else None,
        })
    return summary


def export(output, rows):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    summary = summarize(rows)
    csv_file(output / "summary.csv", summary)
    csv_file(output / "per_question.csv", rows)

    wb = Workbook()
    wb.remove(wb.active)
    for title, records in (("Summary", summary), ("Routing cases", rows)):
        sheet = wb.create_sheet(title)
        if not records:
            continue
        sheet.append(list(records[0]))
        for rec in records:
            sheet.append(list(rec.values()))
        for cells in sheet.columns:
            width = min(56, max(12, max(len(str(c.value or "")) for c in cells) + 2))
            sheet.column_dimensions[get_column_letter(cells[0].column)].width = width
            header = str(cells[0].value or "")
            for cell in cells:
                if cell.data_type == "f":
                    cell.data_type = "s"
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                if cell.row == 1:
                    cell.font = Font(color="FFFFFF", bold=True)
                    cell.fill = PatternFill("solid", fgColor="163953")
                elif "rate" in header or "accuracy" in header:
                    if isinstance(cell.value, float):
                        cell.number_format = "0.0%"
                elif isinstance(cell.value, float):
                    cell.number_format = "0.00000"
        sheet.freeze_panes = "D2" if title == "Routing cases" else "B2"
        sheet.auto_filter.ref = sheet.dimensions
    wb.save(output / "routing_benchmark.xlsx")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud", action="store_true", help="Run billable plan-only OpenRouter evaluation")
    parser.add_argument("--no-guardrails", action="store_true", help="Skip input_guardrail model during planning")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / time.strftime("routing-%Y%m%d-%H%M%S"))
    args = parser.parse_args()
    if args.cloud and not os.getenv("OPENROUTER_API_KEY"):
        parser.error("Configure OPENROUTER_API_KEY in .env before running --cloud.")

    cases = validate_cases(load(CASES))
    counts = dict(Counter(c["category"] for c in cases))
    print(f"Validated {len(cases)} routing cases: {counts}")
    if not args.cloud:
        print("Dry run complete. Pass --cloud to execute plan-only Supervisor routing on OpenRouter.")
        return

    index = Index(mode="bm25")
    graph = build_assistant_graph(index, cloud=True, llm_supervisor=True,
                                  guardrails_enabled=not args.no_guardrails, plan_only=True)
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "manifest.json", {
        "cases": digest(CASES),
        "count": len(cases),
        "categories": counts,
        "supervisor_model": models.CHAT,
        "guardrail_model": None if args.no_guardrails else models.GUARDRAIL,
        "prompt": PROMPT_VERSION,
        "scope": "Plan-only Supervisor routing, language detection, image_style selection, and input guardrail",
    })
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool, \
         (args.output / "turns.jsonl").open("w", encoding="utf8") as stream:
        for row in pool.map(lambda c: run_plan_only(graph, c), cases):
            rows.append(row)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
    summary = export(args.output, rows)
    print(json.dumps(summary[0], indent=2))
    print(args.output)


if __name__ == "__main__":
    main()
