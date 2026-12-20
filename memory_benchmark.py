"""Evaluate multi-turn chat memory, cross-chat isolation, pronoun resolution, and per-query cap resets."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time

from assistant import models
from assistant.chats import ChatStore
from assistant.corpus import digest
from assistant.index import DATA, Index, ROOT, load, save
from benchmark import csv_file

CASES = ROOT / "evaluation/memory_cases.json"


def check_turn(spec, result):
    ans_low = (result.get("answer") or "").lower().replace(",", "")
    route_ok = True
    if spec.get("expected_route") == "chat":
        route_ok = result.get("route") == "chat"
    elif spec.get("expected_route") == "text":
        route_ok = result.get("route") in ("text", "figure", "table") and result.get("coverage") == "supported"

    contains_ok = all(tok.lower() in ans_low for tok in spec.get("must_contain_all", []))
    not_contains_ok = all(tok.lower() not in ans_low for tok in spec.get("must_not_contain", []))
    no_gen_ok = True
    if spec.get("must_not_have_generated_image"):
        no_gen_ok = not any(im.get("kind") == "generated" for im in result.get("images", []))
    return route_ok and contains_ok and not_contains_ok and no_gen_ok, {
        "route_ok": route_ok, "contains_ok": contains_ok,
        "not_contains_ok": not_contains_ok, "no_gen_ok": no_gen_ok,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud", action="store_true", help="Run billable multi-turn memory benchmark")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / time.strftime("memory-%Y%m%d-%H%M%S"))
    args = parser.parse_args()
    if args.cloud and not os.getenv("OPENROUTER_API_KEY"):
        parser.error("Configure OPENROUTER_API_KEY in .env before running --cloud.")

    cases = load(CASES)
    print(f"Validated {len(cases)} multi-turn memory scenarios ({sum(len(c['turns']) for c in cases)} turns).")
    if not args.cloud:
        return

    from assistant.pipeline import Assistant
    winner_path = DATA / (DATA / "current").read_text(encoding="ascii").strip() / "winner.json"
    selection = load(winner_path) if winner_path.exists() else {}
    idx = Index(**selection)
    idx.check_model()

    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "manifest.json", {
        "cases": digest(CASES),
        "selection": selection,
        "chat_model": models.CHAT,
        "guardrail_model": models.GUARDRAIL,
    })
    scenario_rows, turn_rows = [], []
    with tempfile.TemporaryDirectory() as tmp:
        store = ChatStore(root=Path(tmp))
        for case in cases:
            assistant = Assistant(idx, cloud=True, record=False,
                                  max_plan_steps=case.get("max_plan_steps", 8))
            cid = case["id"]
            seed_history = list(case.get("seed_history") or [])
            all_passed = True
            total_s = 0.0
            total_cost = 0.0
            for idx_t, tspec in enumerate(case["turns"], 1):
                history = seed_history + store.history_for(cid)
                res = assistant.answer(tspec["question"], history=history)
                store.append_turn(cid, res)
                ok, details = check_turn(tspec, res)
                all_passed = all_passed and ok
                total_s += res["timing"]["total"]
                if isinstance(res.get("cost_usd"), (int, float)):
                    total_cost += res["cost_usd"]
                turn_rows.append({
                    "scenario": case["id"], "category": case["category"], "turn": idx_t,
                    "question": tspec["question"], "route": res["route"], "coverage": res["coverage"],
                    "plan_steps": res["plan_steps"], "passed": ok, **details,
                    "seconds": res["timing"]["total"], "cost_usd": res.get("cost_usd"),
                    "answer": res.get("answer", ""),
                })
            scenario_rows.append({
                "id": case["id"], "category": case["category"], "turns": len(case["turns"]),
                "passed": all_passed, "total_seconds": round(total_s, 2),
                "total_cost_usd": round(total_cost, 5), "description": case["description"],
            })
            print(f"{case['id']} [{case['category']}]: passed={all_passed} ({round(total_s, 2)}s)", flush=True)

    csv_file(args.output / "summary.csv", scenario_rows)
    csv_file(args.output / "per_turn.csv", turn_rows)
    save(args.output / "summary.json", {
        "scenarios": len(scenario_rows),
        "scenarios_passed": sum(r["passed"] for r in scenario_rows),
        "scenario_pass_rate": sum(r["passed"] for r in scenario_rows) / len(scenario_rows),
        "turns": len(turn_rows),
        "turns_passed": sum(r["passed"] for r in turn_rows),
        "total_cost_usd": round(sum(r["total_cost_usd"] for r in scenario_rows), 5),
    })
    print(json.dumps(load(args.output / "summary.json"), indent=2))
    print(args.output)


if __name__ == "__main__":
    main()
