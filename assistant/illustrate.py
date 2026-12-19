"""Generate candidates in memory. Only a verified candidate may be published."""
import hashlib
import io
import json
import textwrap
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont

from . import models

INK = "#142d42"
CHECKS = ("objects", "layout", "labels", "directions", "evidence")
CHECK_DESCRIPTIONS = {
    "objects": "True only if the required objects or process steps are present without misleading additions.",
    "layout": "True only if the arrangement and relationships match the illustration brief.",
    "labels": "True only if required labels are legible, accurate and associated with the correct elements.",
    "directions": "True only if the arrows and leader lines agree with the brief; an arrow is not required if the brief does not call for one.",
    "evidence": "True only if the visible scientific claims and relationships are supported by the cited evidence.",
}
VERIFICATION_SCHEMA = {
    "name": "image_verification",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            **{name: {"type": "boolean", "description": description}
               for name, description in CHECK_DESCRIPTIONS.items()},
            "issues": {"type": "array", "items": {"type": "string"},
                       "description": "Specific defects and required repairs for failed checks; empty when all checks pass."},
            "uncertain": {"type": "boolean", "description": "True if a required check cannot be decided from the image and evidence."},
        },
        "required": [*CHECKS, "issues", "uncertain"],
        "additionalProperties": False,
    },
}
LOCAL_BRIEF_SCHEMA = {
    "name": "local_flowchart_brief",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "compatible": {
                "type": "boolean",
                "description": "True ONLY if image_task is a textbook scientific process that can be drawn as a 2-5 step flowchart using the sources. False for any free-form picture, landscape, scene, field, house, portrait, or non-flowchart image.",
            },
            "title": {"type": "string", "description": "Short diagram title under 44 characters (empty if compatible is false)."},
            "labels": {"type": "array", "items": {"type": "string"}, "description": "2-5 sequential process steps, each under 52 characters (empty if compatible is false)."},
            "relationships": {"type": "array", "items": {"type": "string"}, "description": "Required scientific facts (empty if compatible is false)."},
        },
        "required": ["compatible", "title", "labels", "relationships"],
        "additionalProperties": False,
    },
}
AI_BRIEF_SCHEMA = {
    "name": "ai_illustration_brief",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "title": {"type": "string", "description": "Short illustration title under 44 characters matching image_task."},
            "labels": {"type": "array", "items": {"type": "string"}, "description": "Visible labels for scientific diagrams, or empty array [] for free-form scenes that need no text labels."},
            "relationships": {"type": "array", "items": {"type": "string"}, "description": "Required visual elements or scientific facts matching image_task."},
            "grounded": {"type": "boolean", "description": "True if this is a scientific diagram grounded in the textbook sources; false for free-form pictures or scenes."},
        },
        "required": ["title", "labels", "relationships", "grounded"],
        "additionalProperties": False,
    },
}
REPAIR_LABELS_SCHEMA = {
    "name": "repair_flowchart_labels",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "labels": {"type": "array", "items": {"type": "string"}, "description": "2-5 short repaired English flowchart steps."},
        },
        "required": ["labels"],
        "additionalProperties": False,
    },
}
ECLIPSE = {
    "title": "Total solar eclipse",
    "labels": ["Sun", "Moon", "Earth", "Umbra", "Penumbra"],
    "relationships": [
        "Sun, Moon, Earth are aligned in that order.",
        "The Moon casts a narrow dark umbra reaching Earth, surrounded by lighter penumbra.",
        "Label lines point to the appropriate shadow regions. Distances and sizes are schematic.",
    ],
}


def font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def eclipse():
    image = Image.new("RGB", (1100, 500), "#f4f8fc")
    draw = ImageDraw.Draw(image)
    draw.text((48, 40), ECLIPSE["title"], fill=INK, font=font(36))
    draw.text((1050, 60), "Not to scale", fill="#52697c", font=font(20), anchor="rm")
    draw.polygon([(513, 226), (937, 140), (937, 380), (513, 294)], fill="#b8c8da")
    draw.polygon([(513, 226), (850, 256), (850, 264), (513, 294)], fill="#293d55")
    for y, target in [(151, 226), (369, 294)]:
        draw.line((150, y, 513, target), "#d49639", 2)
    for x, radius, color, name in [(150, 109, "#ffbc49", "Sun"), (513, 34, "#687588", "Moon"),
                                   (937, 94, "#368bbb", "Earth")]:
        draw.ellipse((x-radius, 260-radius, x+radius, 260+radius), fill=color)
        draw.text((x, 415), name, anchor="mm", font=font(26), fill=INK)
    for x, y, target, word in [(717, 119, 206, "Penumbra"), (654, 374, 259, "Umbra")]:
        draw.text((x, y), word, anchor="mm", font=font(23), fill=INK)
        draw.line((x, y + (20 if y < target else -20), x, target), "#ad4431", 2)
        draw.ellipse((x-5, target-5, x+5, target+5), fill="#ad4431")
    return image


def flow(brief):
    labels = brief["labels"]
    if not 2 <= len(labels) <= 5 or any(len(label) > 52 for label in labels):
        raise ValueError("Diagram requires two to five short labels.")
    img = Image.new("RGB", (960, 130*len(labels)+112), "#f4f8fc")
    draw = ImageDraw.Draw(img)
    draw.text((480, 53), brief["title"][:44], anchor="mm", font=font(33), fill=INK)
    for i, label in enumerate(labels):
        y = 135 + i*130
        draw.rounded_rectangle((94, y-41, 866, y+41), 18, fill=INK if i == 0 else "#d8e8f7")
        draw.multiline_text((480, y), textwrap.fill(label, 38), anchor="mm", align="center",
                            fill="white" if i == 0 else INK, font=font(25))
        if i:
            draw.line((480, y-89, 480, y-52), INK, 4)
            draw.polygon([(469, y-58), (491, y-58), (480, y-45)], fill=INK)
    return img


@dataclass
class Candidate:
    asset_id: str
    image: Image.Image


def generate_image(brief):
    if brief["style"] == "ai":
        image = models.image(brief)
    elif brief.get("eclipse"):
        image = eclipse()
    else:
        image = flow(brief)
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return Candidate(hashlib.sha256(buf.getvalue()).hexdigest()[:20], image)


def verify_image(candidate, brief, evidence, *, diagnostics=None):
    grounded = brief.get("grounded", True)
    payload = {"brief": brief, "sources": evidence if grounded else []}
    if brief.get("request"):
        payload["request"] = brief["request"]
    result = models.ask(
        "Inspect the actual candidate image independently against the request, brief, and (when grounded) sources. "
        "Read all English labels directly. Reject if the image depicts a different subject than requested, has wrong "
        "arrow direction, shadow placement, unsupported additions, typos, split-screen/collage mashups, or incoherent "
        "lighting. For free-form scenes (grounded=false), accept valid variations the user did not exclude, but still "
        "reject physically inaccurate depictions of real natural phenomena or composite split frames, and set evidence "
        "true only when the scene faithfully and plausibly matches the request and brief. "
        "Assess each check independently. The objects, layout, labels, directions, evidence and uncertain fields "
        "must each be a literal JSON boolean, never a list, description or string. For each failed check provide a "
        "specific actionable repair in issues. Use an empty issues array only when all checks pass. For any "
        "unreadable or unclear required detail set uncertain true.",
        payload, image=candidate.image, model=models.VERIFIER,
        response_schema=VERIFICATION_SCHEMA)
    issues = result.get("issues")
    invalid = [name for name in (*CHECKS, "uncertain") if type(result.get(name)) is not bool]
    if not isinstance(issues, list) or any(not isinstance(item, str) or not item.strip() for item in issues):
        invalid.append("issues")
    invalid.extend(sorted(set(result) - set(VERIFICATION_SCHEMA["schema"]["required"])))
    failed = [name for name in CHECKS if result.get(name) is False]
    if diagnostics is not None:
        diagnostics.update(response=result, invalid_fields=invalid, failed_checks=failed)
    if invalid:
        return "unverified", ["Invalid verifier response fields: " + ", ".join(invalid)]
    if result["uncertain"]:
        return "unverified", issues or ["Uncertain required image checks"]
    if not failed and not issues:
        return "pass", []
    if issues:
        return "retry", issues
    return "unverified", ["Failed checks without repair guidance: " + ", ".join(failed)]


def build_brief(style, image_task, draft, evidence, call):
    is_eclipse = "total solar eclipse" in image_task.lower() and any(
        "4.22" in item["text"] and "eclipse" in item["text"].lower() for item in evidence)
    if is_eclipse:
        brief = dict(ECLIPSE, eclipse=True, grounded=True)
    elif style == "local":
        brief = call(
            "brief", models.ask,
            "Decide whether image_task can be faithfully rendered as a 2-5 step textbook process flowchart "
            "using ONLY the cited sources. Local style CANNOT draw free-form pictures, landscapes, fields, "
            "houses, portraits, or scenic artwork—set compatible false for any of those. Never substitute "
            "a different topic from the sources when image_task asks for something else. If compatible is true, "
            "provide a short title (under 44 chars), 2-5 short ordered steps in labels (each under 52 chars), "
            "and required relationships.",
            dict(image_task=image_task, answer=draft, sources=evidence, style=style),
            response_schema=LOCAL_BRIEF_SCHEMA,
        )
        if not brief or brief.get("compatible") is False:
            raise ValueError("Local diagram mode only supports textbook eclipse and process flowcharts. "
                             "Switch Drawing to AI image · paid for free-form scenes.")
        brief.setdefault("grounded", True)
    else:
        brief = call(
            "brief", models.ask,
            "Create an English illustration brief strictly matching image_task. Never substitute a different topic "
            "from the text answer or sources. Stay faithful to image_task's exact specificity—do NOT invent "
            "unrequested narrower constraints. Describe the actual observable visual outcome in concrete, positive, "
            "physically accurate optical terms (real lighting, shadows, silhouettes, colors, atmosphere, and one "
            "single unified camera perspective—never split-screen, symbolic mashups, or composite panels). "
            "If image_task is a scientific/textbook diagram supported by the cited sources, set grounded true and "
            "use only cited facts with concise labels. If image_task is a free-form picture or scenic view, set "
            "grounded false, labels to [], and describe what a real observer would actually see in title and "
            "relationships (using any relevant physical facts from sources to keep natural phenomena realistic).",
            dict(image_task=image_task, answer=draft, sources=evidence, style=style),
            response_schema=AI_BRIEF_SCHEMA,
        )
        brief.setdefault("grounded", True)

    grounded = bool(brief.get("grounded", True))
    labels = brief.get("labels")
    labels_ok = (isinstance(labels, list)
                 and all(isinstance(label, str) and label.strip() for label in labels)
                 and (bool(labels) if (style == "local" or grounded) else True))
    if (not isinstance(brief.get("title"), str) or not brief["title"].strip()
            or not labels_ok
            or not isinstance(brief.get("relationships"), list) or not brief["relationships"]
            or not all(isinstance(r, str) and r.strip() for r in brief["relationships"])):
        raise ValueError("Incomplete brief")
    brief.update(style=style, grounded=grounded, request=image_task,
                 sources=[s["id"] for s in evidence] if grounded else [])
    return brief, is_eclipse


def repair_brief(brief, is_eclipse, issues, evidence, call):
    if brief["style"] == "ai":
        if is_eclipse:
            updated = dict(brief)
            updated["repair"] = issues
            return updated
        try:
            rewritten = call(
                "brief", models.ask,
                "Rewrite this AI illustration brief in purely POSITIVE, concrete visual descriptions so that "
                "it fixes every issue raised by the verifier without using negative phrasing ('not ...', 'no ...') "
                "that image models misinterpret. Stay faithful to the original request.",
                dict(request=brief.get("request", ""), previous_brief=brief, issues=issues,
                     sources=evidence if brief.get("grounded", True) else []),
                response_schema=AI_BRIEF_SCHEMA,
            )
            if (isinstance(rewritten.get("title"), str) and rewritten["title"].strip()
                    and isinstance(rewritten.get("relationships"), list) and rewritten["relationships"]):
                updated = dict(brief)
                updated["title"] = rewritten["title"].strip()
                updated["labels"] = [x for x in (rewritten.get("labels") or []) if isinstance(x, str) and x.strip()]
                updated["relationships"] = [x for x in rewritten["relationships"] if isinstance(x, str) and x.strip()]
                updated.pop("repair", None)
                return updated
        except models.Unavailable:
            pass
        updated = dict(brief)
        updated["repair"] = issues
        return updated
    if not is_eclipse:
        repair = call("brief", models.ask, "Repair the flowchart labels to address the issues. "
                      "Return JSON labels (ordered array of 2-5 short English strings).",
                      dict(brief=brief, issues=issues, sources=evidence),
                      response_schema=REPAIR_LABELS_SCHEMA)
        labels = repair.get("labels")
        if not isinstance(labels, list) or not all(isinstance(x, str) and x.strip() for x in labels):
            raise ValueError("Invalid repaired labels")
        updated = dict(brief)
        updated["labels"] = labels
        return updated
    return None  # Re-rendering identical deterministic geometry would not repair it.


def run_image_attempt(brief, evidence, call):
    candidate = call("generation", generate_image, brief)
    diagnostics = {}
    status, issues = call("verification", verify_image, candidate, brief, evidence, diagnostics=diagnostics)
    return candidate, status, issues, diagnostics


def illustrate(style, query, draft, evidence, log, call):
    try:
        log["generation"] = "brief"
        brief, is_eclipse = build_brief(style, query, draft, evidence, call)
        log["brief"] = brief
        log["checks"] = []
        for attempt in range(2):
            log["generation"] = "running"
            candidate = call("generation", generate_image, brief)
            log["generation"] = "created"
            log["verification"] = "unverified"
            diagnostics = {}
            status, issues = call("verification", verify_image, candidate, brief, evidence, diagnostics=diagnostics)
            log["checks"].append(dict(id=candidate.asset_id, verdict=status, issues=issues, **diagnostics))
            if status == "pass":
                log.update(verification="pass", generated_id=candidate.asset_id)
                return candidate
            if status != "retry" or attempt:
                break
            repaired = repair_brief(brief, is_eclipse, issues, evidence, call)
            if repaired is None:
                break
            brief = repaired
            log["brief"] = brief
    except (RuntimeError, ValueError, TypeError, KeyError, OSError, IndexError) as exc:
        if log["generation"] != "created":
            log["generation"] = "failed"
        log["image_error"] = str(exc)
    return None
