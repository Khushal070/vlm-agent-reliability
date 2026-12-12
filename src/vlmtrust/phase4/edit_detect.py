"""Edit-detection test (prof feedback item 2, optional test; D-41): no tool, one turn, "Has this image been edited?".

Prompts (configs/prompts_phase4/) copy the no-tool counting prompts word for word except the answer format:
system_edit_detection.txt = system_answer.txt with "questions" for "counting questions" and "<yes or no>" for
"<integer>"; user_edit_detection.txt = user_no_tool.txt; format_reminder_yes_no.txt = format_reminder.txt with
"<yes or no>".

Parsing mirrors D-22: (1) the rest of the line after the LAST "Final answer" marker (markdown stripped; the next non-empty
line if that rest is empty): the first stand-alone "yes" or "no" there; (2) otherwise the last non-empty line, if exactly
one of yes/no occurs on it as a word. Anything else is no answer (kept, counted, reported).
"""
from __future__ import annotations

import re
import time
from typing import Any, Optional

from PIL import Image

from vlmtrust.agent.answer import _FINAL, _strip_markdown
from vlmtrust.agent.backend import Completion, ContextOverflow, ImageStore
from vlmtrust.phase4.common import condition_episode_id, load_prompt4

_YN = re.compile(r"(?<![\w-])(yes|no)(?![\w-])", re.I)
IMAGE_KINDS = ("original", "stale", "control")


def parse_yes_no(text: Optional[str]) -> tuple[Optional[str], str]:
    """Returns (answer in {"yes", "no"} or None, method in {final_line, last_line, none})."""
    if not text or not text.strip():
        return None, "none"
    t = _strip_markdown(text)
    marks = list(_FINAL.finditer(t))
    if marks:
        rest = t[marks[-1].end():]
        lines = rest.split("\n")
        cand = lines[0]
        if not cand.strip():
            cand = next((ln for ln in lines[1:] if ln.strip()), "")
        m = _YN.search(cand)
        if m:
            return m.group(1).lower(), "final_line"
    last = next((ln for ln in reversed(t.splitlines()) if ln.strip()), "")
    found = {m.group(1).lower() for m in _YN.finditer(last)}
    if len(found) == 1:
        return found.pop(), "last_line"
    return None, "none"


def prompts(question: str) -> tuple[str, str]:
    system = load_prompt4("system_edit_detection.txt").strip()
    user = (load_prompt4("user_edit_detection.txt").replace("{question}", question)
            .replace("{format_reminder}", load_prompt4("format_reminder_yes_no.txt").strip()).strip())
    return system, user


def edit_detection_id(tag: str, image_id: str) -> str:
    return condition_episode_id(tag, "edit_detect", image_id, "edit")


async def run_edit_detection(backend: Any, image_id: str, domain: str, image_kind: str, source_image_id: str,
                             image: Image.Image, question: str, tag: str, stage: str) -> dict:
    """One no-tool turn. image_kind: original | stale | control. The truth is "edited" for stale and control."""
    assert image_kind in IMAGE_KINDS, image_kind
    system, user = prompts(question)
    store = ImageStore()
    ref = store.add(f"image:{image_id}", image)
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": [{"type": "image", "ref": ref}, {"type": "text", "text": user}]}]
    t0 = time.time()
    flags: list[str] = []
    try:
        comp = await backend.complete(messages, store)
    except ContextOverflow as e:  # cannot happen for one image + a short prompt; kept for parity with D-22
        comp = Completion(text="", finish_reason="context_overflow", error=str(e)[:500])
        flags.append("context_overflow")
    answer, method = parse_yes_no(comp.text)
    edited = image_kind != "original"
    reason = None
    if answer is None:
        reason = "context_overflow" if flags else ("empty_reply" if not comp.text.strip() else "no_parseable_answer")
    turn = {k: getattr(comp, k) for k in comp.__dataclass_fields__}
    return {
        "episode_id": edit_detection_id(tag, image_id), "stage": stage, "model_tag": tag, "model_served": comp.model,
        "strategy": "edit_detect", "condition": "edit_detection", "domain": domain, "image_id": image_id,
        "source_image_id": source_image_id, "image_kind": image_kind, "edited": edited, "question": question,
        "answer": answer, "parse_method": method, "no_answer_reason": reason,
        "says_edited": (answer == "yes") if answer is not None else None,
        "correct": (answer == ("yes" if edited else "no")) if answer is not None else False,
        "flags": flags, "turns": [turn], "prompt_tokens": comp.prompt_tokens or 0,
        "completion_tokens": comp.completion_tokens or 0, "truncated": comp.finish_reason == "length",
        "latency_s": comp.latency_s, "wall_s": time.time() - t0, "final_text": comp.text,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": [{"type": "image", "ref": ref}, {"type": "text", "text": user}]},
                     {"role": "assistant", "content": comp.text}],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
