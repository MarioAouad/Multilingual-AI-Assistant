"""LangGraph supervisor and worker agent orchestration."""
from collections import Counter
import re
import time
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from . import models
from .corpus import render
from .illustrate import build_brief, generate_image, repair_brief, verify_image

DEFAULT_MAX_PLAN_STEPS = 8
DEFAULT_MAX_RETRIES = 3
DEFAULT_MAX_RAG_RETRIES = 1
DEFAULT_MAX_IMAGE_RETRIES = 1
COVERAGE_RANK = {"missing": 0, "partial": 1, "supported": 2}
NEEDS_HANDOFF = re.compile(
    r"\b(?:it|its|this|that|them|they|these|those|"
    r"the (?:phenomenon|process|object|cloud|phase|type|genus|result|event|effect))\b",
    re.I,
)
SUPERVISOR_HANDOFF_SCHEMA = {
    "name": "supervisor_image_handoff",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "image_task": {
                "type": "string",
                "description": "Concrete, self-contained English drawing prompt resolving any pronouns or references using the RAG findings, without adding unrequested narrower constraints.",
            },
            "image_style": {
                "type": "string",
                "enum": ["local", "ai"],
                "description": "'local' only for a total solar eclipse alignment schematic or a 2-5 step textbook process flowchart; 'ai' for any scenic picture, landscape, object, or general illustration.",
            },
        },
        "required": ["image_task", "image_style"],
        "additionalProperties": False,
    },
}
SUPERVISOR_RESPONSE_SCHEMA = {
    "name": "supervisor_response",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "message": {
                "type": "string",
                "description": "Concise, natural, friendly chatbot reply (1-3 sentences) in reply_language explaining the answer in genuinely fresh everyday wording—do NOT copy or mirror the sentence structure of the PDF quote. If an illustration was generated, briefly acknowledge it naturally. Do not include [S1] tags inside message.",
            },
            "sources": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Source IDs from the RAG findings that support message (e.g. ['S1']).",
            },
            "image_caption": {
                "type": "string",
                "description": "Short caption in reply_language for the generated illustration (empty string if no generated illustration).",
            },
        },
        "required": ["message", "sources", "image_caption"],
        "additionalProperties": False,
    },
}
SUPERVISOR_INTAKE_SCHEMA = {
    "name": "supervisor_intake",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "language": {
                "type": "string",
                "enum": ["en", "fr", "ar"],
                "description": "Detected language of the user question.",
            },
            "reply_language": {
                "type": "string",
                "enum": ["en", "fr", "ar"],
                "description": "Language for the final reply (match input language unless user requested another).",
            },
            "english_query": {
                "type": "string",
                "description": "Faithful English translation of the full user question (or verbatim if already English), preserving all numbers, units, negation, and figure/table references.",
            },
            "plan": {
                "type": "array",
                "items": {"type": "string", "enum": ["rag", "image_gen"]},
                "description": "Ordered list of worker agents to run.",
            },
            "rag_task": {
                "type": "string",
                "description": "Focused English task for the textbook RAG agent (empty string if 'rag' is not in plan). Exclude any unrelated free-form drawing request.",
            },
            "image_task": {
                "type": "string",
                "description": "Focused English drawing task for the image generation agent (empty string if 'image_gen' is not in plan). State the exact subject the user asked to draw.",
            },
            "image_style": {
                "type": "string",
                "enum": ["local", "ai"],
                "description": "Drawing backend when image_gen is in plan: 'local' ONLY for a total solar eclipse alignment diagram or a simple 2-5 step textbook process flowchart; 'ai' for any picture, scene, landscape, object, or visual illustration.",
            },
            "reason": {
                "type": "string",
                "description": "Brief rationale for the chosen plan and split.",
            },
        },
        "required": ["language", "reply_language", "english_query", "plan", "rag_task", "image_task", "image_style", "reason"],
        "additionalProperties": False,
    },
}


class AssistantState(TypedDict, total=False):
    question: str
    requested_language: str
    requested_reply: str
    style: str
    requested_style: str
    history: list[dict[str, Any]]
    language: str
    reply_language: str
    query: str
    rag_task: str
    image_task: str
    draw: bool
    plan: list[str]
    plan_index: int
    plan_steps: int
    max_plan_steps: int
    retries: int
    max_retries: int
    rag_retries: int
    max_rag_retries: int
    image_retries: int
    max_image_retries: int
    next_agent: str
    last_agent: str
    satisfied: bool
    stop_reason: str
    trace: list[dict[str, Any]]
    entries: list[Any]
    clarification: str
    rag_retry_figure: Any
    all_sources: list[dict[str, Any]]
    used_ids: list[str]
    illustrate_sources: list[dict[str, Any]]
    brief: dict[str, Any] | None
    is_eclipse: bool
    image_status: str
    image_issues: list[str]
    image_repairable: bool
    verified_candidate: Any
    log: dict[str, Any]


def _timed(log, stage, fn, *args, **kwargs):
    started = time.perf_counter()
    try:
        return fn(*args, **kwargs)
    finally:
        log["timing"][stage] = log["timing"].get(stage, 0) + round(time.perf_counter() - started, 4)


def build_assistant_graph(index, cloud, *, llm_supervisor=True):
    """Build and compile the supervisor + RAG + image-generation LangGraph."""
    from . import pipeline

    def _plan_with_llm(log, q, req_lang, req_reply, style, history):
        decision = _timed(
            log,
            "supervisor_plan",
            models.ask,
            "You are the Supervisor of a multilingual textbook assistant (OpenStax Astronomy 2e and Practical "
            "Meteorology: Clouds) with two worker agents: 'rag' (textbook search, tables, original PDF figures, "
            "grounded Q&A) and 'image_gen' (generates new diagrams or pictures). "
            "1) Use conversation_history (if non-empty) to resolve follow-up references like 'it', 'that', "
            "'what about the Moon?', or 'draw it' into completely self-contained tasks. "
            "2) Detect the input language (en, fr, or ar) and target reply_language (match input unless user "
            "explicitly asked to reply in another language). "
            "3) Translate the full question faithfully into english_query (or copy verbatim if already English), "
            "preserving all numbers, units, negation, and figure/table references exactly. "
            "4) Build an ordered plan from ['rag', 'image_gen']: "
            "- Use ['rag'] for normal questions, definitions, table lookups, showing existing PDF figures, "
            "questions asking HOW to draw, or when the user says NOT to draw. "
            "- Use ['rag', 'image_gen'] whenever the user asks BOTH a textbook question AND to draw/generate a new "
            "diagram/picture, OR asks to draw a scientific/textbook diagram that needs textbook facts first. "
            "- Use ['image_gen'] alone ONLY when drawing_style is 'ai' or 'auto' and the user ONLY asks for a "
            "free-form picture/scene (including follow-ups like 'draw that over a lake' resolved from history) "
            "with no new factual question to answer. "
            "5) Choose image_style: use 'local' ONLY for a total solar eclipse alignment diagram or a simple "
            "2-5 step textbook process flowchart (like CME satellite drag or upslope fog formation); use 'ai' "
            "for any picture, photo, landscape, scene, house, field, or general illustration. "
            "6) Split the query cleanly into rag_task (factual/textbook part only, self-contained, omitting "
            "unrelated drawing requests) and image_task (self-contained description of the exact subject to draw). "
            "CRITICAL: Stay faithful to the user's exact specificity—never invent stricter qualifiers the user "
            "did not ask for (for example, keep 'a solar eclipse' as 'a solar eclipse' rather than narrowing it "
            "to 'a total solar eclipse' unless the user asked for 'total'). "
            "If a step is not in plan, set its task string to ''. Never invent extra tasks.",
            dict(
                question=q,
                conversation_history=history,
                requested_language=req_lang,
                requested_reply=req_reply,
                drawing_style=style,
            ),
            response_schema=SUPERVISOR_INTAKE_SCHEMA,
        )
        lang = decision.get("language")
        rep = decision.get("reply_language")
        eng = decision.get("english_query")
        plan = decision.get("plan")
        rag_task = decision.get("rag_task")
        image_task = decision.get("image_task")
        chosen_style = decision.get("image_style")
        if (lang not in ("en", "fr", "ar") or rep not in ("en", "fr", "ar")
                or not isinstance(eng, str) or not eng.strip()
                or not isinstance(plan, list) or not plan
                or any(step not in ("rag", "image_gen") for step in plan)
                or chosen_style not in ("local", "ai")
                or not isinstance(rag_task, str) or not isinstance(image_task, str)):
            raise models.Unavailable("Invalid supervisor plan response")
        # Deduplicate while preserving order.
        plan = list(dict.fromkeys(plan))
        # Respect explicit user dropdown / CLI overrides.
        if req_lang != "auto":
            lang = req_lang
        if req_reply != "auto":
            rep = req_reply
        effective_style = chosen_style if style == "auto" else style
        # Guardrail: verify numbers, units, and citation tokens survived translation.
        if lang != "en" and Counter(pipeline.protected_tokens(q)) != Counter(pipeline.protected_tokens(eng)):
            raise models.Unavailable("Translation changed numbers, units or citations.")
        # Guardrail: honor explicit drawing negation even if LLM over-planned.
        if "image_gen" in plan and (pipeline.negates_drawing(q) or pipeline.negates_drawing(eng)):
            plan = [step for step in plan if step != "image_gen"] or ["rag"]
            image_task = ""
        # Local diagram mode always requires textbook RAG grounding before drawing.
        if effective_style == "local" and plan == ["image_gen"]:
            plan = ["rag", "image_gen"]
            if not rag_task.strip():
                rag_task = eng.strip()
        if "rag" in plan and not rag_task.strip():
            rag_task = eng.strip()
        if "image_gen" in plan and not image_task.strip():
            image_task = eng.strip()
        return dict(
            language=lang,
            reply_language=rep,
            query=eng.strip(),
            plan=plan,
            rag_task=rag_task.strip() if "rag" in plan else "",
            image_task=image_task.strip() if "image_gen" in plan else "",
            style=effective_style,
            reason=str(decision.get("reason") or ""),
        )

    def supervisor_intake(state: AssistantState) -> AssistantState:
        log = state["log"]
        trace = list(state.get("trace", []))
        q = state["question"]
        req_lang = state["requested_language"]
        req_reply = state["requested_reply"]
        style = state["style"]
        history = state.get("history", [])
        preset_plan = state.get("plan")
        used_llm_planner = False
        plan_reason = ""

        if cloud and llm_supervisor and not preset_plan:
            try:
                planned = _plan_with_llm(log, q, req_lang, req_reply, style, history)
                language = planned["language"]
                reply = planned["reply_language"]
                query = planned["query"]
                plan = planned["plan"]
                rag_task = planned["rag_task"]
                image_task = planned["image_task"]
                effective_style = planned["style"]
                draw = "image_gen" in plan
                plan_reason = planned["reason"]
                used_llm_planner = True
            except models.Unavailable as exc:
                # If non-English input translation failed or changed numbers, fail safely as translation_failed.
                fallback_lang = pipeline.language_of(q) if req_lang == "auto" else req_lang
                if fallback_lang != "en":
                    log["language"] = fallback_lang
                    log["reply_language"] = fallback_lang if req_reply == "auto" else req_reply
                    log.update(route="translation_failed",
                               answer="Input translation failed. Try the question in English.")
                    log["warnings"].append(str(exc))
                    trace.append({"node": "supervisor_intake", "planner": "llm", "language": fallback_lang,
                                  "plan": [], "stop_reason": "translation_failed"})
                    return {
                        "language": log["language"], "reply_language": log["reply_language"],
                        "query": "", "rag_task": "", "image_task": "", "draw": False,
                        "plan": [], "plan_index": 0, "satisfied": True,
                        "stop_reason": "translation_failed", "trace": trace, "log": log,
                    }
                log["warnings"].append(str(exc) + " Using fallback planner.")

        if not used_llm_planner:
            language = pipeline.language_of(q) if req_lang == "auto" else req_lang
            reply = req_reply
            if reply == "auto":
                pref = re.search(r"\b(?:in|en)\s+(english|anglais|french|français|arabic|arabe)\b", q, re.I)
                reply = language if not pref else {
                    "english": "en", "anglais": "en", "french": "fr",
                    "français": "fr", "arabic": "ar", "arabe": "ar",
                }[pref[1].lower()]
            log["language"] = language
            log["reply_language"] = reply

            if not cloud and language != "en":
                log.update(
                    route="translation_unavailable",
                    answer="La recherche hors ligne nécessite une question en anglais."
                    if language == "fr" else "Offline search needs an English question.",
                )
                trace.append({"node": "supervisor_intake", "planner": "rules", "language": language,
                              "reply_language": reply, "plan": [], "stop_reason": "offline_non_english"})
                return {
                    "language": language, "reply_language": reply, "query": "", "rag_task": "",
                    "image_task": "", "draw": False, "plan": [], "plan_index": 0, "satisfied": True,
                    "stop_reason": "offline_non_english", "trace": trace, "log": log,
                }

            try:
                query = _timed(log, "input_translation", pipeline.translate_input, q, language)
            except models.Unavailable as exc:
                log.update(route="translation_failed",
                           answer="Input translation failed. Try the question in English.")
                log["warnings"].append(str(exc))
                trace.append({"node": "supervisor_intake", "planner": "rules", "language": language,
                              "reply_language": reply, "plan": [], "stop_reason": "translation_failed"})
                return {
                    "language": language, "reply_language": reply, "query": "", "rag_task": "",
                    "image_task": "", "draw": False, "plan": [], "plan_index": 0, "satisfied": True,
                    "stop_reason": "translation_failed", "trace": trace, "log": log,
                }

            draw = pipeline.requests_drawing(q) and (language == "en" or pipeline.requests_drawing(query))
            rag_task, image_task = pipeline.split_tasks(query, draw)
            effective_style = "local" if style == "auto" else style
            plan = list(preset_plan) if preset_plan else (["rag", "image_gen"] if draw else ["rag"])
            if preset_plan and "image_gen" in plan:
                draw = True
                if not image_task:
                    image_task = query
        else:
            log["language"] = language
            log["reply_language"] = reply

        log["query"] = query
        entries, clarification = pipeline.resolve(index, rag_task) if "rag" in plan else ([], "")

        if clarification and not preset_plan:
            plan = ["clarify"]
            log["route"] = "clarify"
            log["draft"] = clarification
            if draw:
                log["generation"] = "skipped"
        else:
            if draw:
                log.update(generation="skipped", route="illustration")
            if entries:
                log["route"] = entries[0][1]["kind"].lower() + ("+illustration" if draw else "")

        log["plan"] = list(plan)
        trace.append({
            "node": "supervisor_intake",
            "planner": "llm" if used_llm_planner else "rules",
            "language": language,
            "reply_language": reply,
            "query": query,
            "rag_task": rag_task,
            "image_task": image_task,
            "image_style": effective_style if draw else "",
            "plan": list(plan),
            **({"reason": plan_reason} if plan_reason else {}),
        })
        return {
            "language": language,
            "reply_language": reply,
            "query": query,
            "rag_task": rag_task,
            "image_task": image_task,
            "style": effective_style,
            "requested_style": style,
            "draw": draw,
            "entries": entries,
            "clarification": clarification,
            "plan": plan,
            "plan_index": 0,
            "last_agent": "",
            "satisfied": False,
            "stop_reason": "",
            "trace": trace,
            "log": log,
        }

    def supervisor(state: AssistantState) -> AssistantState:
        log = state["log"]
        trace = list(state.get("trace", []))
        plan = list(state.get("plan", []))
        plan_index = state.get("plan_index", 0)
        plan_steps = state.get("plan_steps", 0)
        max_plan_steps = state.get("max_plan_steps", DEFAULT_MAX_PLAN_STEPS)
        retries = state.get("retries", 0)
        max_retries = state.get("max_retries", DEFAULT_MAX_RETRIES)
        rag_retries = state.get("rag_retries", 0)
        max_rag_retries = state.get("max_rag_retries", DEFAULT_MAX_RAG_RETRIES)
        image_retries = state.get("image_retries", 0)
        max_image_retries = state.get("max_image_retries", DEFAULT_MAX_IMAGE_RETRIES)
        last_agent = state.get("last_agent", "")

        if state.get("satisfied"):
            trace.append({"node": "supervisor", "decision": "supervisor_respond",
                          "reason": state.get("stop_reason") or "satisfied"})
            return {"next_agent": "supervisor_respond", "trace": trace}

        # Evaluate output from the worker that just ran.
        if last_agent == "rag_agent":
            coverage = log["coverage"]
            if (cloud and not state.get("entries") and coverage in ("partial", "missing")
                    and rag_retries < max_rag_retries and retries < max_retries):
                ref_fig = pipeline.referenced_figure(index, state.get("rag_task") or state["query"], state.get("all_sources", []))
                if ref_fig:
                    rag_retries += 1
                    retries += 1
                    trace.append({
                        "node": "supervisor",
                        "review": "rag_retry_needed",
                        "decision": "rag_agent",
                        "retry": True,
                        "reason": "inspect_referenced_figure",
                        "figure": ref_fig[1]["ref"],
                        "plan_steps": plan_steps,
                        "retries": retries,
                    })
                    return {
                        "next_agent": "rag_agent",
                        "rag_retry_figure": ref_fig,
                        "rag_retries": rag_retries,
                        "retries": retries,
                        "trace": trace,
                    }

            if coverage == "missing":
                # Accept missing evidence cleanly without looping or generating ungrounded images.
                trace.append({
                    "node": "supervisor",
                    "review": "rag_info_missing_accepted",
                    "decision": "supervisor_respond",
                    "reason": "info_missing_accepted",
                    "plan_steps": plan_steps,
                    "retries": retries,
                })
                return {
                    "next_agent": "supervisor_respond",
                    "satisfied": True,
                    "stop_reason": "info_missing_accepted",
                    "trace": trace,
                }

            if coverage == "excerpt":
                trace.append({
                    "node": "supervisor",
                    "review": "rag_excerpt_only",
                    "decision": "supervisor_respond",
                    "reason": "excerpt_only",
                    "plan_steps": plan_steps,
                    "retries": retries,
                })
                return {
                    "next_agent": "supervisor_respond",
                    "satisfied": True,
                    "stop_reason": "excerpt_only",
                    "trace": trace,
                }

            trace.append({"node": "supervisor", "review": "rag_ok", "coverage": coverage})
            plan_index += 1

        elif last_agent == "image_gen_agent":
            status = state.get("image_status", "")
            repairable = state.get("image_repairable", False)
            if status == "pass":
                trace.append({"node": "supervisor", "review": "image_ok", "verdict": "pass"})
                plan_index += 1
            elif status == "retry" and repairable and image_retries < max_image_retries and retries < max_retries:
                image_retries += 1
                retries += 1
                trace.append({
                    "node": "supervisor",
                    "review": "image_retry_needed",
                    "decision": "image_gen_agent",
                    "retry": True,
                    "reason": "repair_verification_issues",
                    "issues": state.get("image_issues", []),
                    "plan_steps": plan_steps,
                    "retries": retries,
                })
                return {
                    "next_agent": "image_gen_agent",
                    "image_retries": image_retries,
                    "retries": retries,
                    "trace": trace,
                }
            else:
                reason = "retry_cap_reached" if (status == "retry" and repairable) else "unverified_fail_closed"
                plan_index += 1
                if plan_index >= len(plan):
                    trace.append({
                        "node": "supervisor",
                        "review": "image_withheld",
                        "decision": "supervisor_respond",
                        "reason": reason,
                        "plan_steps": plan_steps,
                        "retries": retries,
                    })
                    return {
                        "next_agent": "supervisor_respond",
                        "plan_index": plan_index,
                        "satisfied": True,
                        "stop_reason": reason,
                        "trace": trace,
                    }

        # Dispatch next planned step (bounded by max_plan_steps, separate from retries).
        if plan_index >= len(plan):
            trace.append({
                "node": "supervisor",
                "decision": "supervisor_respond",
                "reason": "plan_complete",
                "plan_steps": plan_steps,
                "retries": retries,
            })
            return {
                "next_agent": "supervisor_respond",
                "plan_index": plan_index,
                "satisfied": True,
                "stop_reason": "plan_complete",
                "trace": trace,
            }

        if plan_steps >= max_plan_steps:
            trace.append({
                "node": "supervisor",
                "decision": "supervisor_respond",
                "reason": "plan_cap_reached",
                "plan_steps": plan_steps,
                "retries": retries,
            })
            return {
                "next_agent": "supervisor_respond",
                "plan_index": plan_index,
                "satisfied": True,
                "stop_reason": "plan_cap_reached",
                "trace": trace,
            }

        step = plan[plan_index]
        if step == "clarify":
            trace.append({"node": "supervisor", "decision": "supervisor_respond", "reason": "clarify"})
            return {
                "next_agent": "supervisor_respond",
                "plan_index": plan_index + 1,
                "satisfied": True,
                "stop_reason": "clarify",
                "trace": trace,
            }
        if step == "rag":
            plan_steps += 1
            trace.append({"node": "supervisor", "decision": "rag_agent", "retry": False,
                          "plan_step": plan_steps, "retries": retries})
            return {
                "next_agent": "rag_agent",
                "plan_index": plan_index,
                "plan_steps": plan_steps,
                "rag_retry_figure": None,
                "trace": trace,
            }
        if step == "image_gen":
            if not cloud:
                trace.append({"node": "supervisor", "decision": "supervisor_respond", "reason": "offline_no_verification"})
                return {
                    "next_agent": "supervisor_respond",
                    "plan_index": plan_index,
                    "satisfied": True,
                    "stop_reason": "offline_no_verification",
                    "trace": trace,
                }
            image_task = state.get("image_task") or state["query"]
            style = state.get("style", "local")
            req_style = state.get("requested_style", style)
            # General RAG -> image handoff: if image_task still has unresolved references after RAG, refine it.
            if (llm_supervisor and last_agent == "rag_agent" and log.get("draft")
                    and NEEDS_HANDOFF.search(image_task)):
                try:
                    handoff = _timed(
                        log,
                        "supervisor_handoff",
                        models.ask,
                        "You are the Supervisor handing off from the RAG agent to the image_gen agent. "
                        "Rewrite image_task into a concrete, self-contained English drawing prompt by resolving "
                        "any pronouns or references ('it', 'that', 'the cloud', etc.) using rag_findings and "
                        "the user's original question. Stay faithful to the user's exact specificity—do NOT add "
                        "unrequested narrower constraints. Choose image_style ('local' only for a total solar "
                        "eclipse alignment schematic or 2-5 step textbook process flowchart; 'ai' for all scenic "
                        "pictures or general illustrations).",
                        dict(
                            question=state["question"],
                            rag_task=state.get("rag_task", ""),
                            rag_findings=log["draft"],
                            image_task=image_task,
                        ),
                        response_schema=SUPERVISOR_HANDOFF_SCHEMA,
                    )
                    if isinstance(handoff.get("image_task"), str) and handoff["image_task"].strip():
                        image_task = handoff["image_task"].strip()
                    if req_style == "auto" and handoff.get("image_style") in ("local", "ai"):
                        style = handoff["image_style"]
                except models.Unavailable:
                    pass
            plan_steps += 1
            trace.append({"node": "supervisor", "decision": "image_gen_agent", "retry": False,
                          "image_task": image_task, "image_style": style,
                          "plan_step": plan_steps, "retries": retries})
            return {
                "next_agent": "image_gen_agent",
                "image_task": image_task,
                "style": style,
                "plan_index": plan_index,
                "plan_steps": plan_steps,
                "trace": trace,
            }

        trace.append({"node": "supervisor", "decision": "supervisor_respond", "reason": f"unknown_step:{step}"})
        return {
            "next_agent": "supervisor_respond",
            "plan_index": plan_index,
            "satisfied": True,
            "stop_reason": f"unknown_step:{step}",
            "trace": trace,
        }

    def rag_agent(state: AssistantState) -> AssistantState:
        log = state["log"]
        trace = list(state.get("trace", []))
        query = state.get("rag_task") or state["query"]
        image_task = state.get("image_task") or state["query"]
        draw = state["draw"]
        entries = list(state.get("entries", []))

        def call(stage, fn, *args, **kwargs):
            return _timed(log, stage, fn, *args, **kwargs)

        # Supervisor-directed retry: inspect a referenced figure and re-draft.
        retry_fig = state.get("rag_retry_figure")
        if retry_fig is not None:
            p, a = retry_fig
            sources = state.get("all_sources", [])
            used = state.get("used_ids", [])
            improved = False
            try:
                crop = render(index.folder, p, a)
                observation = call(
                    "vision", models.ask,
                    "Read the source crop. Transcribe visible labels, directions and relationships in "
                    "English. Mark uncertainty explicitly. Return JSON with key observations.",
                    dict(question=query, caption=a["caption"]), image=crop,
                )
                obs_text = pipeline.format_observations(observation)
                if obs_text:
                    fig_item = pipeline.source(p, a["caption"] + "\nObservations: " + obs_text, a)
                    trial_sources = [fig_item] + [dict(s) for s in sources]
                    for i, s in enumerate(trial_sources, 1):
                        s["id"] = f"S{i}"
                    trial_quotes = []
                    trial = call("draft", pipeline.draft_from_model, query, trial_sources, quotes_out=trial_quotes)
                    if (COVERAGE_RANK.get(trial[1], -1) > COVERAGE_RANK.get(log["coverage"], -1)
                            or (trial[1] == log["coverage"] == "partial" and "S1" in trial[2])):
                        sources = trial_sources
                        log["draft"], log["coverage"], used = trial
                        log["quotes"] = trial_quotes
                        entries = [(p, a)]
                        log["original_ids"].append(f"{p['id']}:{a['kind']} {a['ref']}")
                        log["images"].append(dict(kind="original", label=fig_item["label"],
                                                  href=fig_item["href"], data=models.encode(crop)))
                        log["route"] = "figure+illustration" if draw else "figure"
                        log["sources"] = _attach_quotes(
                            [s for i, s in enumerate(sources) if i < len(entries) or s["id"] in used],
                            trial_quotes,
                        )
                        improved = True
            except (RuntimeError, OSError, ValueError):
                pass

            illustrate_sources = _build_illustrate_sources(index, image_task, draw, log["sources"], sources)
            trace.append({"node": "rag_agent", "retry": True, "figure": a["ref"],
                          "improved": improved, "coverage": log["coverage"]})
            return {
                "entries": entries,
                "rag_retry_figure": None,
                "all_sources": sources,
                "used_ids": used,
                "illustrate_sources": illustrate_sources,
                "last_agent": "rag_agent",
                "trace": trace,
                "log": log,
            }

        # Standard initial RAG pass.
        try:
            ranked = call("retrieval", index.retrieve_chunks, query)
        except models.Unavailable as exc:
            log["warnings"].append(str(exc) + " Using keyword search.")
            ranked = index.retrieve_chunks(query, mode="bm25")
        log["ranked"] = [c["id"] for c in ranked]
        packed = index.pack(ranked)
        log["evidence_ids"] = [c["id"] for c in packed]

        sources = []
        for p, a in entries:
            ref = f"{a['kind']} {a['ref']}"
            item = pipeline.source(p, a["caption"], a)
            sources.append(item)
            if a["kind"] == "Table":
                item["text"] += "\n" + "\n".join(" | ".join(row) for row in a["cells"])
                if not pipeline.needs_table_vision(a, query):
                    continue
            try:
                crop = render(index.folder, p, a)
                log["original_ids"].append(f"{p['id']}:{ref}")
                log["images"].append(dict(kind="original", label=item["label"], href=item["href"],
                                          data=models.encode(crop)))
                if cloud:
                    observation = call(
                        "vision", models.ask,
                        "Read the source crop. Transcribe visible labels, directions and relationships in "
                        "English. Mark uncertainty explicitly. Return JSON with key observations.",
                        dict(question=query, caption=a["caption"]), image=crop,
                    )
                    obs_text = pipeline.format_observations(observation)
                    if obs_text:
                        item["text"] += "\nObservations: " + obs_text
            except (RuntimeError, OSError, ValueError) as exc:
                log["warnings"].append("Source inspection unavailable. " + str(exc))

        sources.extend(pipeline.source(index.pages[c["page"]], c["text"]) for c in packed)
        for i, s in enumerate(sources, 1):
            s["id"] = f"S{i}"

        extracted_quotes = []
        if cloud and sources:
            try:
                result = call("draft", pipeline.draft_from_model, query, sources, quotes_out=extracted_quotes)
            except models.Unavailable as exc:
                log["warnings"].append(str(exc) + " Showing search results only.")
                result = pipeline.excerpt(query, sources)
        else:
            result = pipeline.excerpt(query, sources)

        log["draft"], log["coverage"], used = result
        log["quotes"] = extracted_quotes
        log["sources"] = _attach_quotes(
            [s for i, s in enumerate(sources) if i < len(entries) or s["id"] in used],
            extracted_quotes,
        )
        if log["coverage"] == "excerpt":
            log["warnings"].append("English source excerpt only. Relevance has not been verified.")
            log["sources"] = list({s["id"]: s for s in log["sources"] + sources[:3]}.values())

        illustrate_sources = _build_illustrate_sources(index, query, draw, log["sources"], sources)
        trace.append({
            "node": "rag_agent",
            "retry": False,
            "coverage": log["coverage"],
            "sources": len(log["sources"]),
            "originals": len(log["original_ids"]),
        })
        return {
            "entries": entries,
            "all_sources": sources,
            "used_ids": used,
            "illustrate_sources": illustrate_sources,
            "last_agent": "rag_agent",
            "trace": trace,
            "log": log,
        }

    def image_gen_agent(state: AssistantState) -> AssistantState:
        log = state["log"]
        trace = list(state.get("trace", []))
        style = state["style"]
        rag_task = state.get("rag_task") or ""
        image_task = state.get("image_task") or state["query"]
        evidence = list(state.get("illustrate_sources") or log.get("sources") or [])
        brief = state.get("brief")
        is_eclipse = state.get("is_eclipse", False)
        # Avoid leaking an unrelated RAG answer into a separate image task brief.
        brief_draft = log["draft"] if (not rag_task or image_task == rag_task) else ""

        def call(stage, fn, *args, **kwargs):
            return _timed(log, stage, fn, *args, **kwargs)

        try:
            if brief is None:
                log["generation"] = "brief"
                brief, is_eclipse = build_brief(style, image_task, brief_draft, evidence, call)
                log["brief"] = brief
                log["checks"] = []
            else:
                repaired = repair_brief(brief, is_eclipse, state.get("image_issues", []), evidence, call)
                if repaired is None:
                    trace.append({"node": "image_gen_agent", "verdict": "unverified", "repairable": False})
                    return {
                        "image_status": "unverified",
                        "image_repairable": False,
                        "last_agent": "image_gen_agent",
                        "trace": trace,
                        "log": log,
                    }
                brief = repaired
                log["brief"] = brief

            log["generation"] = "running"
            candidate = call("generation", generate_image, brief)
            log["generation"] = "created"
            log["verification"] = "unverified"
            diagnostics = {}
            status, issues = call("verification", verify_image, candidate, brief, evidence, diagnostics=diagnostics)
            log["checks"].append(dict(id=candidate.asset_id, verdict=status, issues=issues, **diagnostics))

            verified_candidate = None
            if status == "pass":
                log.update(verification="pass", generated_id=candidate.asset_id)
                verified_candidate = candidate

            repairable = (style == "ai") or (not is_eclipse)
            trace.append({
                "node": "image_gen_agent",
                "attempt": len(log["checks"]),
                "style": style,
                "verdict": status,
                "repairable": repairable,
            })
            return {
                "brief": brief,
                "is_eclipse": is_eclipse,
                "image_status": status,
                "image_issues": issues,
                "image_repairable": repairable,
                "verified_candidate": verified_candidate,
                "last_agent": "image_gen_agent",
                "trace": trace,
                "log": log,
            }
        except (RuntimeError, ValueError, TypeError, KeyError, OSError, IndexError) as exc:
            if log["generation"] != "created":
                log["generation"] = "failed"
            log["image_error"] = str(exc)
            trace.append({"node": "image_gen_agent", "verdict": "failed", "error": type(exc).__name__})
            return {
                "brief": brief,
                "is_eclipse": is_eclipse,
                "image_status": "failed",
                "image_issues": [str(exc)],
                "image_repairable": False,
                "verified_candidate": None,
                "last_agent": "image_gen_agent",
                "trace": trace,
                "log": log,
            }

    def supervisor_respond(state: AssistantState) -> AssistantState:
        log = state["log"]
        trace = list(state.get("trace", []))
        draw = state.get("draw", False)
        reply = state.get("reply_language", log["reply_language"])

        def call(stage, fn, *args, **kwargs):
            return _timed(log, stage, fn, *args, **kwargs)

        candidate = state.get("verified_candidate")
        if candidate is not None:
            log["images"].append(dict(
                kind="generated",
                label=log["brief"]["title"],
                data=models.encode(candidate.image),
            ))
            if not log["draft"] and state.get("plan") == ["image_gen"]:
                log["draft"] = f"Here is the generated illustration: {log['brief']['title']}."
                log["coverage"] = "supported"

        if draw and log["route"] != "clarify" and log["verification"] != "pass":
            msg = "No new illustration was verified. Any available original is shown separately."
            if log.get("image_error") and "Local diagram mode" in log["image_error"]:
                msg = log["image_error"]
            log["warnings"].append(msg)

        synthesized = False
        if (cloud and llm_supervisor and log["coverage"] in ("supported", "partial")
                and state.get("used_ids")
                and log["route"] not in ("clarify", "translation_unavailable", "translation_failed")):
            rag_summary = log["draft"].strip()
            pdf_quotes = log.get("quotes") or []
            gen_title = log["brief"]["title"] if candidate is not None else ""
            try:
                synth = call(
                    "supervisor_respond",
                    models.ask,
                    "You are the Supervisor delivering the final reply to the user in reply_language. "
                    "Reformulate the RAG findings in genuinely fresh, plain everyday chatbot language "
                    "(1-2 short sentences)—do NOT copy or mirror the sentence structure of the PDF quotes, "
                    "because the exact PDF quotes are shown separately in the expandable source panels. "
                    "Keep every number, unit, and scientific fact exact. If coverage is partial, briefly note "
                    "what is missing. If generated_illustration is non-empty, briefly mention it naturally. "
                    "Return JSON with message (no [S1] tags), sources (non-empty subset of valid_sources), "
                    "and image_caption (in reply_language if generated_illustration is non-empty, else '').",
                    dict(
                        question=state["question"],
                        conversation_history=state.get("history", []),
                        reply_language=reply,
                        coverage=log["coverage"],
                        rag_findings=rag_summary,
                        pdf_quotes=pdf_quotes,
                        valid_sources=state["used_ids"],
                        generated_illustration=gen_title,
                    ),
                    response_schema=SUPERVISOR_RESPONSE_SCHEMA,
                )
                msg = synth.get("message")
                src_ids = synth.get("sources")
                allowed_ids = set(state["used_ids"])
                if (isinstance(msg, str) and msg.strip() and not re.search(r"\[S\d+\]", msg)
                        and isinstance(src_ids, list) and src_ids
                        and all(isinstance(k, str) and k in allowed_ids for k in src_ids)):
                    src_ids = list(dict.fromkeys(src_ids))
                    tags = " ".join(f"[{k}]" for k in src_ids)
                    log["answer"] = f"{msg.strip()} {tags}"
                    caption = synth.get("image_caption")
                    if candidate is not None and isinstance(caption, str) and caption.strip():
                        for item in log["images"]:
                            if item["kind"] == "generated":
                                item["label"] = caption.strip()
                    synthesized = True
            except models.Unavailable:
                pass

        if not synthesized and log["route"] not in ("translation_unavailable", "translation_failed"):
            log["answer"] = log["draft"]
            if reply != "en" and cloud:
                try:
                    localized = call("output_translation", pipeline.translate_output, log["draft"], reply)
                    if re.findall(r"\[S\d+\]", localized) != re.findall(r"\[S\d+\]", log["draft"]):
                        raise models.Unavailable("Citation order changed")
                    log["answer"] = localized
                except models.Unavailable as exc:
                    log["warnings"].append(str(exc) + " Showing the English draft.")
                for item in log["images"]:
                    if item["kind"] == "generated":
                        try:
                            item["label"] = call("caption", pipeline.translate_output, item["label"], reply)
                        except models.Unavailable:
                            log["warnings"].append("The illustration title remains in English.")

        trace.append({
            "node": "supervisor_respond",
            "synthesized": synthesized,
            "route": log["route"],
            "coverage": log["coverage"],
            "stop_reason": state.get("stop_reason", ""),
        })
        log["plan"] = state.get("plan", [])
        log["plan_steps"] = state.get("plan_steps", 0)
        log["retries"] = state.get("retries", 0)
        log["rag_retries"] = state.get("rag_retries", 0)
        log["image_retries"] = state.get("image_retries", 0)
        log["stop_reason"] = state.get("stop_reason", "")
        log["trace"] = trace
        return {"trace": trace, "log": log}

    builder = StateGraph(AssistantState)
    builder.add_node("supervisor_intake", supervisor_intake)
    builder.add_node("supervisor", supervisor)
    builder.add_node("rag_agent", rag_agent)
    builder.add_node("image_gen_agent", image_gen_agent)
    builder.add_node("supervisor_respond", supervisor_respond)

    builder.add_edge(START, "supervisor_intake")
    builder.add_edge("supervisor_intake", "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        lambda state: state["next_agent"],
        {
            "rag_agent": "rag_agent",
            "image_gen_agent": "image_gen_agent",
            "supervisor_respond": "supervisor_respond",
        },
    )
    builder.add_edge("rag_agent", "supervisor")
    builder.add_edge("image_gen_agent", "supervisor")
    builder.add_edge("supervisor_respond", END)
    return builder.compile()


def _attach_quotes(sources, quotes):
    by_id = {}
    for q in quotes:
        by_id.setdefault(q["source"], []).append(q["text"])
    result = []
    for s in sources:
        item = dict(s)
        if s["id"] in by_id:
            item["quotes"] = by_id[s["id"]]
        result.append(item)
    return result


def _build_illustrate_sources(index, query, draw, cited_sources, all_sources):
    from . import pipeline

    illustrate_sources = list(cited_sources)
    if draw and re.search(r"total solar eclipse", query, re.I):
        eclipse_page = index.pages.get("astro-27")
        if eclipse_page and not any("4.22" in s["text"] and s["page"] == "astro-27"
                                    for s in illustrate_sources):
            context = pipeline.source(eclipse_page, " ".join(eclipse_page["text"].split())[:1700])
            context["id"] = f"S{len(all_sources) + 1}"
            illustrate_sources.append(context)
    return illustrate_sources
