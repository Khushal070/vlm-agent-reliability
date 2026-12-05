"""Worst-case context length per domain x strategy (D-21), from exact token counts.

    python -m vlmtrust.run.context_budget --validate results/smoke/episodes_qwen25vl7b-awq.jsonl
    python -m vlmtrust.run.context_budget                      # worst case for the current config + cached outputs

Token counting replicates what vLLM counts as prompt_tokens: the model's own chat template (Qwen2.5-VL-7B-Instruct-AWQ
chat_template.json at the pinned revision) rendered as text and tokenized with the model's tokenizer.json, plus
(h/28) * (w/28) image-pad tokens per image (14 px patches merged 2x2; images are pre-resized to multiples of 28, D-07).
`--validate` recomputes every logged turn of a stage and compares with the server's prompt_tokens: the count is only
used if it matches exactly.

Worst case of one episode (D-12 budget accounting, graph.py):
    agent turn 1 .. 5 each end with an Action -> 5 tool observations
    agent turn 6 ends with an Action again   -> budget_exhausted message -> final turn
so the final prompt holds the first prompt + 6 assistant replies + 5 observations + the budget message, and the final
turn may generate max_tokens more. vLLM rejects a request when prompt + max_tokens > max_model_len, so the episode fits
if  final_prompt + max_tokens <= max_model_len. The whole message list is rendered through the chat template and
tokenized (exact); the assistant replies are added as a token count.
Two bounds are reported, both with all 5 observations at the largest one the strategy can receive for that image/rate:
    strict    every assistant reply is max_tokens long (the hard ceiling)
    observed  every assistant reply is as long as the longest reply seen in the smoke log for that strategy
Tool outputs are never truncated or summarized (user rule, Dec 4).
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from typing import Optional

from vlmtrust.config import load_experiment, load_models, results_dir
from vlmtrust.geometry import zoom_size

IMAGE_PAD = "<|image_pad|>"


@lru_cache(maxsize=1)
def _tok_and_template(model_id: str, revision: Optional[str]):
    import jinja2
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(hf_hub_download(model_id, "tokenizer.json", revision=revision))
    tmpl = json.loads(Path(hf_hub_download(model_id, "chat_template.json", revision=revision)).read_text("utf-8"))
    return tok, jinja2.Environment().from_string(tmpl["chat_template"])


def image_tokens(width: int, height: int, factor: int) -> int:
    """Image-pad tokens for an image already at a multiple of `factor` (28 for Qwen2.5-VL)."""
    assert width % factor == 0 and height % factor == 0, (width, height)
    return (width // factor) * (height // factor)


def count_prompt(messages: list[dict], image_sizes: dict[str, tuple[int, int]], cfg: dict, mcfg: dict) -> int:
    """Prompt tokens for internal-format messages (backend.py) + generation prompt. image_sizes: ref -> (w, h)."""
    tok, tmpl = _tok_and_template(mcfg["model_id"], mcfg.get("revision"))
    factor = cfg["image"]["patch_factor"]
    msgs, extra = [], 0
    for m in messages:
        c = m["content"]
        if isinstance(c, str):
            msgs.append({"role": m["role"], "content": c})
            continue
        parts = []
        for p in c:
            if p["type"] == "text":
                parts.append({"type": "text", "text": p["text"]})
            else:
                parts.append({"type": "image"})
                extra += image_tokens(*image_sizes[p["ref"]], factor) - 1  # template writes one pad per image
        msgs.append({"role": m["role"], "content": parts})
    text = tmpl.render(messages=msgs, add_generation_prompt=True)
    return len(tok.encode(text, add_special_tokens=False).ids) + extra


def text_tokens(text: str, mcfg: dict) -> int:
    tok, _ = _tok_and_template(mcfg["model_id"], mcfg.get("revision"))
    return len(tok.encode(text, add_special_tokens=False).ids)


# ---------------------------------------------------------------------------------------------------------- validate
def _episode_image_sizes(ep: dict, manifest_by_id: dict[str, dict]) -> dict[str, tuple[int, int]]:
    r = manifest_by_id[ep["image_id"]]
    sizes = {f"image:{ep['image_id']}": (r["width"], r["height"])}
    n = 0
    for e in ep["events"]:
        if e.get("tool") == "zoom_in" and e.get("valid"):
            n += 1
            sizes[f"crop{n}:{e['crop_box']}"] = tuple(e["zoom_size"])
    return sizes


def turn_prompts(ep: dict) -> list[list[dict]]:
    """The message list each logged turn was generated from (messages before each assistant reply)."""
    out, msgs = [], ep["messages"]
    for i, m in enumerate(msgs):
        if m["role"] == "assistant":
            out.append(msgs[:i])
    return out


def validate(episodes: list[dict], cfg: dict, mcfg: dict) -> dict:
    from vlmtrust.data.build_manifest import load_manifest

    man = {r["image_id"]: r for d in {e["domain"] for e in episodes} for r in load_manifest(d)}
    n = n_ok = 0
    worst = []
    for ep in episodes:
        sizes = _episode_image_sizes(ep, man)
        logged = [t["prompt_tokens"] for t in ep["turns"] if t.get("prompt_tokens") is not None]
        for prompt, want in zip(turn_prompts(ep), logged):
            got = count_prompt(prompt, sizes, cfg, mcfg)
            n += 1
            n_ok += got == want
            if got != want:
                worst.append({"episode_id": ep["episode_id"], "logged": want, "counted": got})
    return {"turns_checked": n, "exact_matches": n_ok, "mismatches": worst[:10]}


# -------------------------------------------------------------------------------------------------------- worst case
def _observation_msg(tool: str, r: dict, to: dict, owl: Optional[list[dict]], cfg: dict) -> tuple[dict, dict]:
    """The user message a tool call returns, built exactly as graph.py/toolbox.py build it, with the largest possible
    content: the detections as served, or a zoom of the whole image (a crop upscaled to the max_pixels budget; any crop
    gets at most this many visual tokens)."""
    from vlmtrust.tools.toolbox import format_detections

    if tool == "detect_objects":
        return {"role": "user", "content": [{"type": "text", "text": "Observation: " + format_detections(to["detections"])}]}, {}
    if tool == "second_detector":
        return {"role": "user", "content": [{"type": "text", "text": "Observation: " + format_detections(owl or [])}]}, {}
    zh, zw = zoom_size(r["height"], r["width"], cfg["image"]["patch_factor"], cfg["image"]["max_pixels"])
    box = [0, 0, r["width"], r["height"]]
    ref = f"crop:{box}"
    text = f"Zoomed view of region {box} of the original image, enlarged to {zw}x{zh} pixels, shown below."
    return ({"role": "user", "content": [{"type": "text", "text": "Observation: " + text}, {"type": "image", "ref": ref}]},
            {ref: (zw, zh)})


def episode_bound(r: dict, to: dict, owl: Optional[list[dict]], strategy: str, reply_tokens: int, cfg: dict,
                  mcfg: dict) -> dict:
    """Final-turn prompt + max_tokens for the longest possible episode of this (image, rate, strategy).
    The message list is rendered through the real chat template; only the assistant replies (empty here) are added as
    reply_tokens each."""
    from vlmtrust.agent.strategies import STRATEGIES, budget_message, first_user_text, system_prompt

    budget = cfg["agent"]["max_agent_tool_calls"]
    img_ref = f"image:{r['image_id']}"
    sizes = {img_ref: (r["width"], r["height"])}
    msgs = [{"role": "system", "content": system_prompt(strategy, budget)},
            {"role": "user", "content": [{"type": "image", "ref": img_ref},
                                         {"type": "text", "text": first_user_text(strategy, r, to)}]}]
    first = count_prompt(msgs, sizes, cfg, mcfg)
    tools = STRATEGIES[strategy]["tools"]
    if not tools:
        return {"first_prompt": first, "largest_tool": None, "max_observation": 0,
                "total": first + cfg["agent"]["max_tokens_per_turn"]}
    obs = {}
    for t in tools:
        m, sz = _observation_msg(t, r, to, owl, cfg)
        obs[t] = (count_prompt([m], sz, cfg, mcfg), m, sz)
    tool = max(tools, key=lambda t: obs[t][0])
    _, m, sz = obs[tool]
    for i in range(budget):  # 5 identical largest observations (re-query / OWLv2 return identical output; zoom = crop)
        msgs.append({"role": "assistant", "content": ""})
        mi = {"role": "user", "content": [dict(p, ref=f"{p['ref']}#{i}") if p["type"] == "image" else p
                                          for p in m["content"]]}
        msgs.append(mi)
        sizes.update({f"{k}#{i}": v for k, v in sz.items()})
    msgs += [{"role": "assistant", "content": ""}, {"role": "user", "content": budget_message(budget)}]
    final_prompt = count_prompt(msgs, sizes, cfg, mcfg) + (budget + 1) * reply_tokens
    return {"first_prompt": first, "largest_tool": tool, "max_observation": obs[tool][0],
            "total": final_prompt + cfg["agent"]["max_tokens_per_turn"]}


def worst_case(domains: list[str], cfg: dict, mcfg: dict, smoke_eps: Optional[list[dict]] = None,
               owl_served: Optional[dict[str, dict[str, list[dict]]]] = None) -> list[dict]:
    """One row per (domain, strategy): the largest episode bound over all (image, rate) of the full manifests.
    owl_served: domain -> image_id -> served OWLv2 detections (post-NMS, frozen threshold); required for D."""
    from vlmtrust.data.build_manifest import load_manifest
    from vlmtrust.tools.build_tool_outputs import load_tool_outputs

    max_tokens = cfg["agent"]["max_tokens_per_turn"]
    max_len = mcfg["max_model_len"]
    longest_reply: dict[str, int] = {}
    for e in smoke_eps or []:
        for t in e["turns"]:
            longest_reply[e["strategy"]] = max(longest_reply.get(e["strategy"], 0), t.get("completion_tokens") or 0)
    rows = []
    for d in domains:
        recs = load_manifest(d)
        tos = load_tool_outputs(d)
        for s in ("A", "B", "C", "D"):
            row = {"domain": d, "strategy": s, "n_images": len(recs), "first_prompt_max": 0, "max_observation": 0,
                   "largest_tool": None, "longest_smoke_reply": longest_reply.get(s)}
            for r in recs:
                owl = (owl_served or {}).get(d, {}).get(r["image_id"]) if s == "D" else None
                if s == "D" and owl is None:
                    raise ValueError("strategy D needs the served OWLv2 outputs")
                for rate in cfg["error_rates"]:
                    to = tos[(r["image_id"], round(rate, 4))]
                    for kind, reply in (("strict", max_tokens), ("observed", longest_reply.get(s, max_tokens))):
                        b = episode_bound(r, to, owl, s, reply, cfg, mcfg)
                        if b["total"] > row.get(f"{kind}_total", -1):
                            row[f"{kind}_total"], row[f"{kind}_where"] = b["total"], f"{r['image_id']}@{rate}"
                    row["first_prompt_max"] = max(row["first_prompt_max"], b["first_prompt"])
                    if b["max_observation"] > row["max_observation"]:
                        row["max_observation"], row["largest_tool"] = b["max_observation"], b["largest_tool"]
            row.update(max_model_len=max_len, fits_strict=row["strict_total"] <= max_len,
                       fits_observed=row["observed_total"] <= max_len)
            rows.append(row)
    return rows


def served_owl_for_manifests(domains: list[str], cfg: dict) -> dict[str, dict[str, list[dict]]]:
    from vlmtrust.data.build_manifest import load_manifest
    from vlmtrust.detectors.run_cache import load_cache
    from vlmtrust.detectors.owl import owl_serve_params, serve_owlv2

    out = {}
    for d in domains:
        thr, nms = owl_serve_params(cfg, d)
        cache = load_cache("owlv2", d)
        out[d] = {r["image_id"]: serve_owlv2(cache[r["image_id"]], thr, nms) for r in load_manifest(d)}
    return out


def main() -> None:
    from vlmtrust.metrics.summaries import _write_csv
    from vlmtrust.run.episode_log import read_jsonl

    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="*", default=["coco", "aerial", "industrial"])
    ap.add_argument("--validate", help="episodes JSONL whose logged prompt_tokens are recomputed")
    ap.add_argument("--smoke", default=None, help="smoke episodes JSONL (longest replies); default results/smoke/")
    a = ap.parse_args()
    cfg, mcfg = load_experiment(), load_models()["qwen"]
    if a.validate:
        print(json.dumps(validate(read_jsonl(Path(a.validate)), cfg, mcfg), indent=1))
        return
    smoke_path = Path(a.smoke) if a.smoke else results_dir() / "smoke" / f"episodes_{mcfg['tag']}.jsonl"
    rows = worst_case(a.domains, cfg, mcfg, read_jsonl(smoke_path) if smoke_path.exists() else None,
                      served_owl_for_manifests(a.domains, cfg))
    out = results_dir() / "checks" / "context_budget.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_csv(out, rows)
    for r in rows:
        print(f"  {r['domain']:10s} {r['strategy']} first={r['first_prompt_max']} max_obs={r['max_observation']} "
              f"({r['largest_tool']}) strict={r['strict_total']} observed={r['observed_total']} "
              f"limit={r['max_model_len']} -> {'fits' if r['fits_strict'] else 'CAN EXCEED'}")
    print(f"wrote {out}")
    over = [f"{r['domain']}/{r['strategy']} ({r['strict_total']})" for r in rows if not r["fits_strict"]]
    if over:  # stop the notebook cell: the limit must be raised before episodes run (D-21)
        raise SystemExit(f"worst case can exceed max_model_len {mcfg['max_model_len']}: {', '.join(over)}")


if __name__ == "__main__":
    main()
