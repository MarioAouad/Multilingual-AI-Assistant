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
    result = models.ask(
        "Inspect the actual candidate image independently against the brief and sources. Read all English "
        "labels directly. Reject wrong arrow direction, shadow placement, unsupported additions and typos. "
        "Assess each check independently. The objects, layout, labels, directions, evidence and uncertain "
        "fields must each be a literal JSON boolean, never a list, description or string. For each failed "
        "check provide a specific actionable repair in issues. Use an empty issues array only when all "
        "checks pass. For any unreadable or unclear required detail set uncertain true.",
        {"brief": brief, "sources": evidence}, image=candidate.image, model=models.VERIFIER,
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


def illustrate(style, query, draft, evidence, log, call):
    try:
        log["generation"] = "brief"
        is_eclipse = "total solar eclipse" in (query + " " + draft).lower() and any(
            "4.22" in item["text"] and "eclipse" in item["text"].lower() for item in evidence)
        if is_eclipse:
            brief = dict(ECLIPSE, eclipse=True)
        else:
            brief = call("brief", models.ask,
                         "Create an English scientific illustration brief using only the cited facts. "
                         "Return JSON title (under 44 characters), labels (2-5 strings, each under 52 characters), "
                         "relationships (array of required facts). For local style use labels as successive steps "
                         "in a supported process with arrows pointing downward. If no faithful diagram is possible "
                         "return an empty object.",
                         dict(query=query, answer=draft, sources=evidence, style=style))
        if not all(brief.get(k) for k in ("title", "labels", "relationships")):
            raise ValueError("Incomplete brief")
        brief.update(style=style, sources=[s["id"] for s in evidence])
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
            if style == "ai":
                brief["repair"] = issues
            elif not is_eclipse:
                repair = call("brief", models.ask, "Repair the flowchart labels to address the issues. "
                              "Return JSON labels (ordered array of 2-5 short English strings).",
                              dict(brief=brief, issues=issues, sources=evidence))
                brief["labels"] = repair["labels"]
            else:
                break  # Re-rendering identical geometry would not repair it.
    except (RuntimeError, ValueError, TypeError, KeyError, OSError, IndexError) as exc:
        if log["generation"] != "created":
            log["generation"] = "failed"
        log["image_error"] = str(exc)
    return None
