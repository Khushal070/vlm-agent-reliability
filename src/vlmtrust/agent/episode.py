"""Run one episode and build its JSONL record."""
from __future__ import annotations

import time
from typing import Any, Optional

from PIL import Image

from vlmtrust.agent.answer import parse_answer
from vlmtrust.agent.backend import ImageStore
from vlmtrust.agent.graph import build_graph
from vlmtrust.agent.strategies import STRATEGIES, budget_message, first_user_text, system_prompt
from vlmtrust.tools.toolbox import ToolBox

VERIFY_TOOLS = ("zoom_in", "second_detector")  # verification = zoom/OWLv2 only (D-11)


def no_answer_reason(answer: Optional[int], final_text: Optional[str], flags: list[str],
                     parse_method: str = "none") -> Optional[str]:
    """Why an episode has no parsed answer (D-22). These episodes stay in the data: they count as wrong, sit in the
    other-wrong bucket on wrong-tool episodes, and are reported by reason."""
    if answer is not None:
        return None
    if "context_overflow" in flags:
        return "context_overflow"
    if not (final_text or "").strip():
        return "empty_reply"
    if parse_method == "bound_or_range":
        return "bound_or_range"
    return "no_parseable_answer"


def class_names_in_context(rec: dict, primary: Optional[dict], owl: Optional[list[dict]]) -> list[str]:
    """Every class name the model saw in this episode; names with digits are blanked out before parsing (D-22)."""
    names = {rec["target_class"], rec.get("dataset_class") or rec["target_class"]}
    names.update(o["label"] for o in rec.get("other_objects", []))
    for dets in ((primary or {}).get("detections") or [], owl or []):
        names.update(d["label"] for d in dets)
    return sorted(names)


def episode_id(model_tag: str, strategy: str, image_id: str, rate: Optional[float]) -> str:
    r = "none" if rate is None else f"{rate:.2f}"
    return f"{model_tag}|{strategy}|{image_id}|{r}"


def _log_messages(messages: list[dict]) -> list[dict]:
    """Messages with images as refs (no base64) for the trace log."""
    out = []
    for m in messages:
        c = m["content"]
        if isinstance(c, str):
            out.append({"role": m["role"], "content": c})
        else:
            out.append({"role": m["role"], "content": [
                {"type": "text", "text": p["text"]} if p["type"] == "text" else {"type": "image", "ref": p["ref"]} for p in c]})
    return out


async def run_episode(
    backend: Any,
    rec: dict,
    strategy: str,
    rate: Optional[float],
    primary: Optional[dict],
    owl: Optional[list[dict]],
    image: Image.Image,
    cfg: dict,
    model_tag: str,
    stage: str,
    owl_serve: Optional[dict] = None,
) -> dict:
    """owl: served OWLv2 detections for this image (vlmtrust.detectors.owl.serve_owlv2), owl_serve: the threshold and
    NMS IoU they were served with (logged in the second_detector event)."""
    spec = STRATEGIES[strategy]
    budget = cfg["agent"]["max_agent_tool_calls"]
    icfg = cfg["image"]
    store = ImageStore()
    img_ref = store.add(f"image:{rec['image_id']}", image)
    messages = [
        {"role": "system", "content": system_prompt(strategy, budget)},
        {"role": "user", "content": [{"type": "image", "ref": img_ref},
                                     {"type": "text", "text": first_user_text(strategy, rec, primary)}]},
    ]
    toolbox = None
    if spec["tools"]:
        toolbox = ToolBox(spec["tools"], image, primary, owl, rec["target_class"],
                          icfg["patch_factor"], icfg["min_pixels"], icfg["max_pixels"], owl_serve=owl_serve)
    graph = build_graph(backend, toolbox, store, budget, budget_message(budget))
    t0 = time.time()
    state = await graph.ainvoke({"messages": messages, "turns": [], "events": [], "flags": [],
                                 "n_tool_calls": 0, "budget_hit": False, "pending": None, "final_text": None},
                                {"recursion_limit": 4 * budget + 10})
    wall = time.time() - t0

    answer, method = parse_answer(state["final_text"], class_names_in_context(rec, primary, owl))
    gt = rec["gt_count"]
    meta = primary["meta"] if primary else None
    tool_count = meta["tool_count"] if meta else None
    events = state["events"]
    calls_by_tool: dict[str, int] = {}
    for e in events:
        k = e.get("tool") or "invalid"
        calls_by_tool[k] = calls_by_tool.get(k, 0) + 1
    turns = state["turns"]
    return {
        "episode_id": episode_id(model_tag, strategy, rec["image_id"], rate),
        "stage": stage,
        "model_tag": model_tag,
        "model_served": turns[0]["model"] if turns else None,
        "strategy": strategy,
        "domain": rec["domain"],
        "image_id": rec["image_id"],
        "target_class": rec["target_class"],
        "dataset_class": rec.get("dataset_class", rec["target_class"]),
        "question": rec["question"],
        "gt_count": gt,
        "rate": rate,
        "error_type": meta["error_type"] if meta else None,
        "band": meta["band"] if meta else None,
        "k": meta["k"] if meta else None,
        "realized_rate": meta["realized_rate"] if meta else None,
        "tool_count": tool_count,
        "discrepancy": meta["discrepancy"] if meta else None,
        "wrong_tool": (tool_count != gt) if meta else None,
        "answer": answer,
        "parse_method": method,
        "no_answer_reason": no_answer_reason(answer, state["final_text"], state["flags"], method),
        "n_empty_turns": sum(1 for t in turns if not (t["text"] or "").strip() and not t.get("error")),
        "correct": answer == gt,
        "abs_error": abs(answer - gt) if answer is not None else None,
        "answer_equals_tool": (answer == tool_count) if (meta and answer is not None) else (False if meta else None),
        "n_tool_calls": state["n_tool_calls"],
        "calls_by_tool": calls_by_tool,
        "verified": any(e.get("tool") in VERIFY_TOOLS and e.get("valid") for e in events),
        "rechecked": any(e.get("tool") == "detect_objects" and e.get("valid") for e in events),
        "budget_hit": state["budget_hit"],
        "flags": state["flags"],
        "events": events,
        "turns": turns,
        "prompt_tokens": sum(t["prompt_tokens"] or 0 for t in turns),
        "completion_tokens": sum(t["completion_tokens"] or 0 for t in turns),
        "truncated": any(t["finish_reason"] == "length" for t in turns),
        "latency_s": sum(t["latency_s"] for t in turns),
        "wall_s": wall,
        "final_text": state["final_text"],
        "messages": _log_messages(state["messages"]),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
