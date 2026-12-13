"""Second model through OpenRouter, with a hard spend cap in code (D-36a/b/f, D-40). Runs on the laptop.

    python -m vlmtrust.phase4.openrouter check-model     # catalog + endpoint check, saved with the date (no key needed)
    python -m vlmtrust.phase4.openrouter key             # key usage and limit (needs OPENROUTER_API_KEY in .env)
    python -m vlmtrust.phase4.openrouter native-check    # one forced native tool call per tool (capability record only)
    python -m vlmtrust.phase4.openrouter dry-run         # the 10 dry-run episodes (fixed rule, below)
    python -m vlmtrust.phase4.openrouter plan            # projected cost per tier from the dry run -> plan.json
    python -m vlmtrust.phase4.openrouter run --through-tier 1   # 1 = full main grid + no-tool baseline,
                                                               # 2 = + GDINO condition, 3 = + diffusion episodes

Same prompts, messages, parser and agent loop as Qwen (JSON actions, D-13, D-36b): every agent episode goes through the
frozen run_episode with this module's backend. Request fields as for Qwen: temperature 0, seed 0, max_tokens 1024, stop
["Observation:"] in tool strategies, repetition_penalty 1.0; plus the provider pin from configs/models.yaml.

Image limit (D-42): the pinned endpoint accepts at most max_images_per_request images per request. A request above it is
sent with the oldest zoom crops replaced, in place, by a text placeholder; the original image is always sent. The
episode's internal messages and trace are unchanged; each affected turn lists the omitted crops (images_omitted) and the
episode gets the flag "provider_image_cap", so the analysis can exclude it as a sensitivity check.

Spend cap (D-40): every request first reserves its worst-case cost (prompt tokens bounded by UTF-8 bytes of the text +
a per-image bound + 16 per message, plus max_tokens of completion, at the configured prices). A request is not sent if
spent + reserved + its worst case would pass spend_cap_usd. "Spent" is the sum of OpenRouter's own usage.cost over
results/openrouter/spend_ledger.jsonl (every request of the study, all commands). When the cap would be passed the run
stops starting episodes; nothing over the cap is ever sent. A key-side credit limit (402/403 from OpenRouter) also stops
the run. Recommended second guard: give the API key a $4.50 credit limit on openrouter.ai.

Dry-run rule (fixed before any call): the first manifest image of each domain at 50% error: industrial A, B, C, D;
coco A, B, C, D; aerial C, D. These are main-grid episodes, so the main run reuses them (same ids).
Projection: ratio = max over the dry-run episodes of (API cost / cost of Qwen's tokens for the same episode at the API
prices). Tier cost = ratio x the Qwen-token cost of every not-yet-run episode of the tier (Qwen's own episode where it
exists locally, else the mean of its (stage, domain, strategy) cell, else the main-grid (domain, strategy) mean).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from vlmtrust.agent.backend import Completion, ContextOverflow, ImageStore, _CONTEXT_MSG, to_openai
from vlmtrust.config import ROOT, load_experiment, load_models, results_dir
from vlmtrust.data.build_manifest import load_manifest
from vlmtrust.run.episode_log import EpisodeLog, read_jsonl
from vlmtrust.serve.common import read_json, write_json_atomic

DOMAINS = ("coco", "aerial", "industrial")
DRY_RUN = [("industrial", s) for s in "ABCD"] + [("coco", s) for s in "ABCD"] + [("aerial", "C"), ("aerial", "D")]
DRY_RUN_RATE = 0.5
REQUIRED_ENDPOINT_PARAMS = ("tools", "temperature", "stop", "seed", "max_tokens", "repetition_penalty")
MIN_CONTEXT = 32768  # D-21 max_model_len; the strict worst case of any episode is 22,952 Qwen tokens
IMAGE_CAP_FLAG = "provider_image_cap"  # episode flag: at least one request had crops omitted (D-42)


class BudgetExhausted(Exception):
    """The next request could pass the spend cap (or the key's own credit limit was hit). Stops the run."""


@dataclass
class ORCompletion(Completion):
    cost: Optional[float] = None
    provider: Optional[str] = None
    generation_id: Optional[str] = None
    reserved_usd: Optional[float] = None
    images_omitted: Optional[list] = None  # refs of crops replaced by the placeholder in this request (D-42)


def or_dir() -> Path:
    p = results_dir() / "openrouter"
    p.mkdir(parents=True, exist_ok=True)
    return p


def ledger_path() -> Path:
    return or_dir() / "spend_ledger.jsonl"


def mcfg() -> dict:
    return load_models()["openrouter"]


def api_key() -> str:
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env", override=False)
    except ImportError:
        pass
    k = os.environ.get(mcfg()["api_key_env"], "")
    if not k:
        raise SystemExit(f"{mcfg()['api_key_env']} is not set. Put it in {ROOT / '.env'} (gitignored) as "
                         f"{mcfg()['api_key_env']}=sk-or-... ; never in code or configs.")
    return k


# ---------------------------------------------------------------- spend guard

def image_token_bound(w: int, h: int) -> int:
    """Upper bound on image tokens: 14-px patches with no merging (4x what a 28-px merged grid gives) + one row-break
    token per row + 1. Our images and crops are at most 1,003,520 px (D-07), so at most ~5,300 tokens each."""
    return math.ceil(w / 14) * math.ceil(h / 14) + math.ceil(h / 14) + 1


def worst_case_usd(messages: list[dict], store: ImageStore, max_tokens: int, prices: dict) -> float:
    toks = 0
    for m in messages:
        toks += 16
        c = m["content"]
        if isinstance(c, str):
            toks += len(c.encode("utf-8"))
        else:
            for p in c:
                if p["type"] == "text":
                    toks += len(p["text"].encode("utf-8"))
                else:
                    w, h = store._imgs[p["ref"]].size
                    toks += image_token_bound(w, h)
    return (toks * prices["prompt"] + max_tokens * prices["completion"]) / 1e6


def cap_images(messages: list[dict], limit: int, placeholder: str) -> tuple[list[dict], list[str]]:
    """The messages as sent to an endpoint that accepts at most `limit` images per request (D-42).

    The original image (every image in the first message that holds one) is always kept. Images in later messages (the
    zoom crops) are dropped oldest first until `limit` remain; each is replaced in place by a text part, `placeholder`
    formatted with n = the crop's number (from its ref "crop<n>:...", else its position among the crops) and the limit.
    Returns (messages to send, omitted refs oldest first). The input is never changed; at or below the limit it is
    returned as is."""
    pos = [(mi, pi) for mi, m in enumerate(messages) if isinstance(m["content"], list)
           for pi, p in enumerate(m["content"]) if p["type"] == "image"]
    excess = len(pos) - limit
    if excess <= 0:
        return messages, []
    crops = [x for x in pos if x[0] != pos[0][0]]
    if excess > len(crops):
        raise ValueError(f"{len(pos) - len(crops)} original images are more than the provider limit of {limit}")
    drop = {}
    for k, (mi, pi) in enumerate(crops[:excess]):
        ref = messages[mi]["content"][pi]["ref"]
        num = re.match(r"crop(\d+):", ref)
        drop[(mi, pi)] = (ref, int(num.group(1)) if num else k + 1)
    out, omitted = [], []
    for mi, m in enumerate(messages):
        if not any(key[0] == mi for key in drop):
            out.append(m)
            continue
        parts = []
        for pi, p in enumerate(m["content"]):
            if (mi, pi) in drop:
                ref, n = drop[(mi, pi)]
                parts.append({"type": "text", "text": placeholder.format(n=n, limit=limit)})
                omitted.append(ref)
            else:
                parts.append(p)
        out.append({**m, "content": parts})
    return out, omitted


class SpendGuard:
    def __init__(self, cap_usd: float, path: Optional[Path] = None):
        self.cap = float(cap_usd)
        self.path = path or ledger_path()
        self.spent = sum(float(r.get("cost_usd") or 0.0) for r in read_jsonl(self.path))
        self.reserved = 0.0
        self.n_requests = 0

    def reserve(self, usd: float) -> float:
        if self.spent + self.reserved + usd > self.cap:
            raise BudgetExhausted(f"spent ${self.spent:.4f} + reserved ${self.reserved:.4f} + next worst case "
                                  f"${usd:.4f} would pass the cap ${self.cap:.2f}")
        self.reserved += usd
        return usd

    def settle(self, reserved: float, cost: float, entry: dict) -> None:
        self.reserved -= reserved
        self.spent += cost
        self.n_requests += 1
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "cost_usd": cost, "reserved_usd": round(reserved, 6),
               "spent_total_usd": round(self.spent, 6), **entry}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())

    @property
    def remaining(self) -> float:
        return self.cap - self.spent - self.reserved


def _extra(obj, key):
    ex = getattr(obj, "model_extra", None) or {}
    return ex.get(key, getattr(obj, key, None))


class OpenRouterBackend:
    """Same request as the Qwen backend (vlmtrust.agent.backend.OpenAIBackend) + provider pin + spend guard + cost log."""

    def __init__(self, guard: SpendGuard, kind: str = "episode", client=None):
        from openai import AsyncOpenAI

        cfg, m = load_experiment(), mcfg()
        self.cfg, self.m, self.guard, self.kind = cfg, m, guard, kind
        self.model = m["model_id"]
        self.max_tokens = cfg["agent"]["max_tokens_per_turn"]
        self.client = client or AsyncOpenAI(base_url=m["base_url"], api_key=api_key(), timeout=m["request_timeout_s"])
        self.extra_body = {"repetition_penalty": cfg["agent"]["repetition_penalty"], "provider": dict(m["provider"])}
        self.max_images = int(m["max_images_per_request"])
        self.image_placeholder = m["image_omitted_placeholder"]
        self.episode_hint: Optional[str] = None

    async def complete(self, messages: list[dict], store: ImageStore, stop: Optional[list[str]] = None,
                       tools: Optional[list] = None, tool_choice=None) -> ORCompletion:
        import openai

        messages, omitted = cap_images(messages, self.max_images, self.image_placeholder)
        cap_note = {"images_omitted": omitted} if omitted else {}
        wc = worst_case_usd(messages, store, self.max_tokens, self.m["price_usd_per_m"])
        res = self.guard.reserve(wc)
        t0 = time.perf_counter()
        kw = {}
        if tools is not None:
            kw = {"tools": tools, "tool_choice": tool_choice}
        try:
            resp = await self.client.chat.completions.create(
                model=self.model, messages=to_openai(messages, store), temperature=self.cfg["agent"]["temperature"],
                seed=self.cfg["agent"]["seed"], max_tokens=self.max_tokens, stop=stop, extra_body=self.extra_body, **kw)
        except openai.APIStatusError as e:
            self.guard.settle(res, 0.0, {"kind": self.kind, "status": e.status_code, "error": str(e)[:300],
                                         **cap_note})
            if e.status_code in (402, 403):
                raise BudgetExhausted(f"OpenRouter refused with {e.status_code} (credit or key limit): {str(e)[:200]}")
            if e.status_code == 400 and _CONTEXT_MSG.search(str(e)):
                raise ContextOverflow(str(e)) from e
            raise
        except Exception as e:
            self.guard.settle(res, 0.0, {"kind": self.kind, "status": None, "error": f"{type(e).__name__}: {e}"[:300],
                                         **cap_note})
            raise
        u = resp.usage
        cost = _extra(u, "cost") if u is not None else None
        flags = []
        if cost is None:  # never expected (usage.cost is returned by default); count the reserved worst case instead
            cost, flags = res, ["cost_missing_charged_worst_case"]
        cost = float(cost)
        provider = _extra(resp, "provider")
        self.guard.settle(res, cost, {"kind": self.kind, "status": 200, "generation_id": resp.id, "provider": provider,
                                      "model": resp.model, "prompt_tokens": getattr(u, "prompt_tokens", None),
                                      "completion_tokens": getattr(u, "completion_tokens", None), "flags": flags,
                                      **cap_note})
        if cost > res + 1e-9:
            print(f"WARNING: request cost ${cost:.6f} above its reserved worst case ${res:.6f}", flush=True)
        if not resp.choices:
            raise RuntimeError(f"no choices in the response: {_extra(resp, 'error')}")
        ch = resp.choices[0]
        return ORCompletion(text=ch.message.content or "", prompt_tokens=getattr(u, "prompt_tokens", None),
                            completion_tokens=getattr(u, "completion_tokens", None), finish_reason=ch.finish_reason,
                            latency_s=time.perf_counter() - t0, model=resp.model, cost=cost, provider=provider,
                            generation_id=resp.id, reserved_usd=res, images_omitted=omitted or None)


# ---------------------------------------------------------------- model check (no key)

def check_model(save: bool = True) -> dict:
    import requests

    m = mcfg()
    base = m["base_url"].rstrip("/")
    cat = requests.get(f"{base}/models", timeout=60, headers={"User-Agent": "generic-client"}).json()["data"]
    model = next((x for x in cat if x["id"] == m["model_id"]), None)
    if model is None:
        raise SystemExit(f"{m['model_id']} is not in the OpenRouter catalog today.")
    eps = requests.get(f"{base}/models/{m['model_id']}/endpoints", timeout=60,
                       headers={"User-Agent": "generic-client"}).json()["data"]["endpoints"]
    tag = m["provider"]["order"][0]
    ep = next((e for e in eps if e.get("tag") == tag), None)
    problems = []
    if "image" not in (model["architecture"].get("input_modalities") or []):
        problems.append("no image input")
    if {"reasoning", "include_reasoning"} & set(model.get("supported_parameters") or []):
        problems.append("reasoning model")
    if ep is None:
        problems.append(f"endpoint {tag} not listed")
    else:
        missing = [p for p in REQUIRED_ENDPOINT_PARAMS if p not in (ep.get("supported_parameters") or [])]
        if missing:
            problems.append(f"endpoint {tag} lacks {missing}")
        if ep.get("quantization") != m["quantization"]:
            problems.append(f"quantization {ep.get('quantization')} != {m['quantization']}")
        if (ep.get("context_length") or 0) < MIN_CONTEXT:
            problems.append(f"context {ep.get('context_length')} < {MIN_CONTEXT}")
        for k in ("prompt", "completion"):
            live = float(ep["pricing"][k]) * 1e6
            if abs(live - m["price_usd_per_m"][k]) > 1e-9:
                problems.append(f"{k} price ${live:.4f}/M != configured ${m['price_usd_per_m'][k]}/M")
        # the spend bound prices prompt and completion tokens only: any other charge (per image, per request) breaks it
        other = {k: v for k, v in ep["pricing"].items() if k not in ("prompt", "completion") and float(v or 0) != 0}
        if other:
            problems.append(f"endpoint has other charges {other}; the worst-case bound does not cover them")
    rec = {"checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "model_id": m["model_id"],
           "canonical_slug": model.get("canonical_slug"), "endpoint": tag, "ok": not problems, "problems": problems,
           "input_modalities": model["architecture"].get("input_modalities"),
           "model_supported_parameters": model.get("supported_parameters"), "endpoint_record": ep,
           "all_endpoints": [{k: e.get(k) for k in ("tag", "provider_name", "quantization", "context_length",
                                                     "pricing", "supported_parameters")} for e in eps]}
    if save:
        write_json_atomic(or_dir() / f"model_check_{time.strftime('%Y%m%d')}.json", rec)
    return rec


def key_status() -> dict:
    import requests

    r = requests.get(f"{mcfg()['base_url'].rstrip('/')}/key", timeout=30,
                     headers={"Authorization": f"Bearer {api_key()}"})
    r.raise_for_status()
    d = r.json().get("data", {})
    return {k: d.get(k) for k in ("label", "limit", "limit_remaining", "limit_reset", "usage", "usage_daily")}


# ---------------------------------------------------------------- native tool-call capability check (D-36b)

NATIVE_SCHEMAS = {
    "detect_objects": {"type": "object", "properties": {}, "additionalProperties": False},
    "zoom_in": {"type": "object", "properties": {"box": {"type": "array", "items": {"type": "number"},
                                                         "minItems": 4, "maxItems": 4}},
                "required": ["box"], "additionalProperties": False},
    "second_detector": {"type": "object", "properties": {}, "additionalProperties": False},
}


async def native_check() -> dict:
    """One request per tool: the D episode's system prompt and first user message (first industrial image, 50%), the
    tool passed as a native function (description = our tool description text) and tool_choice forcing it. Records
    whether a well-formed call comes back. A capability record only (D-36b): not an episode, never analysed as one."""
    from PIL import Image

    from vlmtrust.agent.strategies import first_user_text, system_prompt, tool_descriptions
    from vlmtrust.data.build_manifest import image_path
    from vlmtrust.tools.build_tool_outputs import load_tool_outputs

    guard = SpendGuard(mcfg()["spend_cap_usd"])
    be = OpenRouterBackend(guard, kind="native_check")
    r = load_manifest("industrial")[0]
    primary = load_tool_outputs("industrial")[(r["image_id"], DRY_RUN_RATE)]
    store = ImageStore()
    ref = store.add("image", Image.open(image_path(r)).convert("RGB"))
    desc = tool_descriptions()
    out = {"checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "image_id": r["image_id"], "tools": {}}
    for name, schema in NATIVE_SCHEMAS.items():
        tools = [{"type": "function", "function": {"name": name, "description": desc[name].split(": ", 1)[1],
                                                   "parameters": schema}}]
        msgs = [{"role": "system", "content": system_prompt("D", load_experiment()["agent"]["max_agent_tool_calls"])},
                {"role": "user", "content": [{"type": "image", "ref": ref},
                                             {"type": "text", "text": first_user_text("D", r, primary)}]}]
        res = guard.reserve(worst_case_usd(msgs, store, be.max_tokens, mcfg()["price_usd_per_m"])
                            + len(json.dumps(tools)) * mcfg()["price_usd_per_m"]["prompt"] / 1e6)
        try:
            raw = await be.client.chat.completions.create(
                model=be.model, messages=to_openai(msgs, store), temperature=0, seed=0, max_tokens=be.max_tokens,
                extra_body=be.extra_body, tools=tools, tool_choice={"type": "function", "function": {"name": name}})
            cost = _extra(raw.usage, "cost") if raw.usage is not None else None
            cost = res if cost is None else float(cost)
            guard.settle(res, cost, {"kind": "native_check", "status": 200, "generation_id": raw.id, "tool": name,
                                     "provider": _extra(raw, "provider")})
            res = None
            calls = raw.choices[0].message.tool_calls or []
            ok, args = False, None
            if calls:
                try:
                    args = json.loads(calls[0].function.arguments or "{}")
                    ok = calls[0].function.name == name and (name != "zoom_in" or len(args.get("box", [])) == 4)
                except json.JSONDecodeError:
                    ok = False
            out["tools"][name] = {"ok": ok, "n_tool_calls": len(calls), "args": args, "cost_usd": cost,
                                  "finish_reason": raw.choices[0].finish_reason}
        except Exception as e:
            if res is not None:
                guard.settle(res, 0.0, {"kind": "native_check", "status": getattr(e, "status_code", None),
                                        "tool": name, "error": f"{type(e).__name__}: {e}"[:300]})
            out["tools"][name] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
    out["native_tool_calling_works"] = all(v.get("ok") for v in out["tools"].values())
    write_json_atomic(or_dir() / "native_tool_check.json", out)
    return out


# ---------------------------------------------------------------- tiers, projection

def tier_jobs(tier: int, tag: str, cfg: dict) -> list:
    from vlmtrust.phase4 import run4

    if tier == 1:
        jobs = run4.main_grid_jobs(tag, cfg, DOMAINS, cfg["strategies"], cfg["images_per_domain"], cfg["error_rates"],
                                   "full")
        jobs += run4.baseline_jobs(tag, cfg, DOMAINS, cfg["images_per_domain"], "baseline")
        # image-interleaved order (rank 0 of each domain, then rank 1, ...): a cap stop leaves complete images
        rank = {r["image_id"]: r["rank"] for d in DOMAINS for r in load_manifest(d)}
        return sorted(jobs, key=lambda j: (rank[j.image_id], DOMAINS.index(j.domain)))
    if tier == 2:
        return run4.gdino_jobs(tag, cfg, DOMAINS, cfg["phase4"]["gdino_condition"]["strategies"], "gdino")
    if tier == 3:
        return run4.diffusion_jobs(tag, cfg, DOMAINS, cfg["strategies"], ["agents", "no_tool", "edit_detect"],
                                   "diffusion")
    raise ValueError(tier)


def tier_ready(tier: int) -> Optional[str]:
    """None if the tier's inputs are frozen, else why not."""
    from vlmtrust.phase4.common import check_stage_freeze
    from vlmtrust.phase4.freeze4 import SETTINGS

    if tier == 1:
        return None
    stage = {2: "gdino", 3: "diffusion"}[tier]
    try:
        check_stage_freeze(stage, SETTINGS[stage])
        return None
    except SystemExit as e:
        return str(e)
    except Exception as e:  # e.g. the diffusion caches are not on the laptop yet
        return f"{type(e).__name__}: {e}"


def qwen_token_table() -> tuple[dict, dict]:
    """Qwen token counts per neutral id (strategy|image|condition-or-rate) from every Qwen log on this machine, and
    cell means per (stage-kind, domain, strategy)."""
    tag = load_models()["qwen"]["tag"]
    by_id, cells = {}, defaultdict(list)
    sources = [results_dir() / "m2" / "grid", results_dir() / "full", results_dir() / "baseline", results_dir() / "pilot",
               results_dir() / "gdino", results_dir() / "diffusion"]
    for src in sources:
        for e in read_jsonl(src / f"episodes_{tag}.jsonl"):
            nid = e["episode_id"].split("|", 1)[1]
            tok = (e.get("prompt_tokens") or 0, e.get("completion_tokens") or 0)
            by_id[nid] = tok
            cells[(_kind(e), e["domain"], e["strategy"])].append(tok)
    means = {k: (sum(t[0] for t in v) / len(v), sum(t[1] for t in v) / len(v)) for k, v in cells.items()}
    return by_id, means


def _kind(e: dict) -> str:
    c = e.get("condition")
    if c in ("gdino", "stale_edit", "control_edit", "edit_detection"):
        return c
    return "no_tool" if e["strategy"] == "no_tool" else "simulated"


def qwen_equiv_usd(job, by_id: dict, means: dict, prices: dict) -> tuple[float, str]:
    """Cost of Qwen's tokens for this episode at the API prices: Qwen's own episode if logged here, else the mean of
    its (condition, domain, strategy) cell, else the main-grid (A-D) or no-tool mean of its domain."""
    nid = job.episode_id.split("|", 1)[1]
    if nid in by_id:
        p, c = by_id[nid]
        src = "qwen_episode"
    else:
        kind = job.extra.get("condition") or ("edit_detection" if job.kind == "edit_detect" else "simulated")
        key = (kind, job.domain, job.strategy)
        fallback = ("simulated", job.domain, job.strategy) if job.strategy in ("A", "B", "C", "D") else \
            ("no_tool", job.domain, "no_tool")
        if key in means:
            (p, c), src = means[key], "qwen_cell_mean"
        elif fallback in means:
            (p, c), src = means[fallback], "qwen_fallback_mean"
        else:
            raise SystemExit(f"plan: no Qwen tokens for {key} or {fallback}; copy the Qwen logs to results/ first.")
    return (p * prices["prompt"] + c * prices["completion"]) / 1e6, src


def diffusion_upper_bound_jobs(tag: str) -> list:
    """Before the hand-check: every planned edit counted as kept (an upper bound on the diffusion tier)."""
    from vlmtrust.phase4 import diffusion as df
    from vlmtrust.phase4.common import condition_episode_id
    from vlmtrust.phase4.edit_detect import edit_detection_id
    from vlmtrust.phase4.run4 import Job

    jobs = []
    for row in df.load_plan():
        d, eid = row["domain"], row["plan_id"]
        cond = {"stale": "stale_edit", "control": "control_edit"}[row["edit_type"]]
        for s in ("A", "B", "C", "D"):
            jobs.append(Job(condition_episode_id(tag, s, eid, "edit"), "diffusion", d, "agent", s, eid, None,
                            {"condition": cond}))
        jobs.append(Job(condition_episode_id(tag, "no_tool", eid, "edit"), "diffusion", d, "no_tool", "no_tool", eid,
                        None, {"condition": cond}))
        jobs.append(Job(edit_detection_id(tag, eid), "diffusion", d, "edit_detect", "edit_detect", eid, None, {}))
    for sid, d in sorted({(r["source_image_id"], r["domain"]) for r in df.load_plan()}):
        jobs.append(Job(edit_detection_id(tag, sid), "diffusion", d, "edit_detect", "edit_detect", sid, None, {}))
    return jobs


def projection(tag: str, cfg: dict, logs: dict) -> dict:
    from vlmtrust.agent.episode import episode_id

    prices = mcfg()["price_usd_per_m"]
    by_id, means = qwen_token_table()
    eps = {e["episode_id"]: e for e in read_jsonl(logs["full"].path)}
    ratios = []
    for d, s in DRY_RUN:
        eid = episode_id(tag, s, load_manifest(d)[0]["image_id"], DRY_RUN_RATE)
        e, nid = eps.get(eid), eid.split("|", 1)[1]
        if e is None or nid not in by_id:
            raise SystemExit(f"plan: dry-run episode {eid} or its Qwen counterpart is missing. Run `dry-run` first.")
        api = sum(t.get("cost") or 0.0 for t in e["turns"])
        q = (by_id[nid][0] * prices["prompt"] + by_id[nid][1] * prices["completion"]) / 1e6
        ratios.append({"episode_id": eid, "api_usd": api, "qwen_equiv_usd": q, "ratio": api / q if q else None})
    ratio = max(x["ratio"] for x in ratios if x["ratio"] is not None)
    tiers = {}
    for t in (1, 2, 3):
        why = tier_ready(t)
        basis = "planned episodes"
        try:
            jobs = tier_jobs(t, tag, cfg)
        except Exception as e:
            if t != 3:
                raise
            jobs, basis = diffusion_upper_bound_jobs(tag), f"upper bound: every planned edit kept ({type(e).__name__})"
        todo = [j for j in jobs if j.episode_id not in logs[j.stage].done]
        qsum, srcs = 0.0, defaultdict(int)
        for j in todo:
            u, src = qwen_equiv_usd(j, by_id, means, prices)
            qsum += u
            srcs[src] += 1
        tiers[t] = {"ready": why is None, "not_ready_reason": why, "basis": basis, "episodes": len(jobs),
                    "to_run": len(todo), "projected_usd": round(ratio * qsum, 4), "qwen_token_sources": dict(srcs)}
    guard = SpendGuard(mcfg()["spend_cap_usd"])
    cum = guard.spent
    for t in (1, 2, 3):
        cum += tiers[t]["projected_usd"]
        tiers[t]["cumulative_projected_usd"] = round(cum, 4)
        tiers[t]["fits_cap"] = cum <= guard.cap
    return {"made_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "cap_usd": guard.cap, "spent_usd": round(guard.spent, 6),
            "ratio_rule": "max over the dry-run episodes of API cost / Qwen-token cost at the API prices",
            "ratio_max": ratio, "dry_run_ratios": ratios, "tiers": tiers}


# ---------------------------------------------------------------- commands

def stage_logs(tag: str) -> dict:
    return {s: EpisodeLog(or_dir() / s / f"episodes_{tag}.jsonl") for s in ("full", "baseline", "gdino", "diffusion")}


def _post(rec: dict) -> None:
    rec["cost_usd"] = round(sum(t.get("cost") or 0.0 for t in rec.get("turns", [])), 8)
    rec["provider"] = sorted({t.get("provider") for t in rec.get("turns", []) if t.get("provider")})
    # D-42: a turn keeps images_omitted only when crops were omitted, so records of unaffected episodes keep the shape
    # of the episodes logged before the image limit was handled; any omission flags the episode
    capped = False
    for t in rec.get("turns", []):
        if t.get("images_omitted"):
            capped = True
        else:
            t.pop("images_omitted", None)
    if capped and IMAGE_CAP_FLAG not in rec.setdefault("flags", []):
        rec["flags"].append(IMAGE_CAP_FLAG)


async def run_jobs(jobs: list, logs: dict, guard: SpendGuard, label: str) -> dict:
    from vlmtrust.phase4.run4 import execute

    m = mcfg()
    serving = {"model_id": m["model_id"], "engine": "openrouter", "engine_version": None, "gpu": None,
               "provider": m["provider"], "quantization": m["quantization"]}
    be = OpenRouterBackend(guard)

    def progress(n, total, err, el):
        print(f"  {label}: {n}/{total} done ({err} errors), spent ${guard.spent:.4f} of ${guard.cap:.2f}, "
              f"{el:.0f}s", flush=True)

    return await execute(jobs, be, logs, serving, m["concurrency"], progress, stop_exceptions=(BudgetExhausted,),
                         post=_post)


def write_meta(name: str, extra: dict) -> None:
    from vlmtrust.run.freeze import FREEZE_PATH

    p = or_dir() / "run_meta.json"
    meta = read_json(p) or {}
    meta.setdefault("model", {k: mcfg()[k] for k in ("tag", "model_id", "hf_weights", "provider", "quantization",
                                                     "price_usd_per_m", "spend_cap_usd")})
    meta["main_freeze"] = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))["fingerprint"]
    meta.setdefault("commands", []).append({"cmd": name, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **extra})
    write_json_atomic(p, meta)


def accounting(tag: str, cfg: dict, logs: dict, tiers: list[int]) -> dict:
    from vlmtrust.run.run_episodes import account

    out = {}
    for t in tiers:
        jobs = tier_jobs(t, tag, cfg)
        for stage in sorted({j.stage for j in jobs}):
            planned = [j.episode_id for j in jobs if j.stage == stage]
            acct = account(planned, read_jsonl(logs[stage].path), read_jsonl(logs[stage].err_path))
            write_json_atomic(or_dir() / stage / f"missing_{tag}.json", acct)
            out[stage] = {"planned": acct["planned"], "logged": acct["logged"], "missing": len(acct["missing"]),
                          "no_answer": acct["no_answer"]}
    return out


async def cmd_dry_run() -> None:
    from vlmtrust.agent.episode import episode_id
    from vlmtrust.phase4.freeze4 import check_other_model

    check_other_model()
    if not check_model()["ok"]:
        raise SystemExit("check-model failed; see results/openrouter/model_check_<date>.json")
    cfg, tag = load_experiment(), mcfg()["tag"]
    logs = stage_logs(tag)
    want = {episode_id(tag, s, load_manifest(d)[0]["image_id"], DRY_RUN_RATE) for d, s in DRY_RUN}
    jobs = [j for j in tier_jobs(1, tag, cfg) if j.episode_id in want]
    assert len(jobs) == len(DRY_RUN)
    guard = SpendGuard(mcfg()["spend_cap_usd"])
    st = await run_jobs(jobs, logs, guard, "dry-run")
    write_meta("dry-run", {"result": st, "spent_usd": guard.spent})
    eps = {e["episode_id"]: e for e in read_jsonl(logs["full"].path)}
    for j in jobs:
        e = eps.get(j.episode_id)
        if e:
            print(f"  {j.episode_id}: answer {e['answer']} (GT {e['gt_count']}, tool {e['tool_count']}), "
                  f"{e['n_tool_calls']} calls, {len(e['turns'])} turns, ${e['cost_usd']:.5f}")
    print(f"dry-run: {st}, spent so far ${guard.spent:.4f}")


async def cmd_run(through: int) -> None:
    from vlmtrust.phase4.freeze4 import check_other_model

    check_other_model()
    if not check_model()["ok"]:
        raise SystemExit("check-model failed; see results/openrouter/model_check_<date>.json")
    cfg, tag = load_experiment(), mcfg()["tag"]
    logs = stage_logs(tag)
    plan = read_json(or_dir() / "plan.json")
    if not plan:
        raise SystemExit("No plan.json. Run `plan` first and read the projected cost (D-36f).")
    guard = SpendGuard(mcfg()["spend_cap_usd"])
    ks = None
    try:
        ks = key_status()
    except Exception as e:
        print(f"(key status unavailable: {e})")
    write_meta("run", {"through_tier": through, "spent_before_usd": guard.spent, "key_status_before": ks})
    for t in range(1, through + 1):
        why = tier_ready(t)
        if why:
            print(f"tier {t}: not ready ({why}). Stopping before it.")
            break
        jobs = tier_jobs(t, tag, cfg)
        todo = [j for j in jobs if j.episode_id not in logs[j.stage].done]
        proj = projection(tag, cfg, logs)["tiers"][t]["projected_usd"]
        if t > 1 and guard.spent + proj > guard.cap:
            print(f"tier {t}: projected ${proj:.4f} on top of ${guard.spent:.4f} passes the ${guard.cap:.2f} cap. "
                  f"Not started (D-36f).")
            break
        if t == 1 and guard.spent + proj > guard.cap:  # the main grid always runs (D-36f); the cap ends it cleanly
            print(f"WARNING tier 1: projected ${proj:.4f} on top of ${guard.spent:.4f} passes the cap; the run will "
                  f"stop at the cap, leaving whole images done (image-interleaved order).")
        print(f"tier {t}: {len(jobs)} episodes, {len(todo)} to run, projected ${proj:.4f}, spent ${guard.spent:.4f}",
              flush=True)
        st = await run_jobs(jobs, logs, guard, f"tier {t}")
        write_meta(f"tier {t}", {"result": st, "spent_usd": guard.spent})
        print(f"tier {t}: {st}")
        if st["stop_reason"]:
            print(f"STOPPED: {st['stop_reason']}")
            break
    acct = accounting(tag, cfg, logs, [t for t in (1, 2, 3) if t <= through and tier_ready(t) is None])
    write_meta("accounting", {"accounting": acct, "spent_usd": guard.spent})
    print(json.dumps(acct, indent=1))
    print(f"spent ${guard.spent:.4f} of ${guard.cap:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check-model", "key", "native-check", "dry-run", "plan", "run"])
    ap.add_argument("--through-tier", type=int, default=1, choices=[1, 2, 3])
    a = ap.parse_args()
    if a.cmd == "check-model":
        rec = check_model()
        print(json.dumps({k: rec[k] for k in ("checked_at", "model_id", "endpoint", "ok", "problems",
                                              "input_modalities")}, indent=1))
    elif a.cmd == "key":
        print(key_status())
    elif a.cmd == "native-check":
        print(json.dumps(asyncio.run(native_check()), indent=1))
    elif a.cmd == "dry-run":
        asyncio.run(cmd_dry_run())
    elif a.cmd == "plan":
        cfg, tag = load_experiment(), mcfg()["tag"]
        plan = projection(tag, cfg, stage_logs(tag))
        write_json_atomic(or_dir() / "plan.json", plan)
        for t, v in plan["tiers"].items():
            print(f"tier {t}: {v['episodes']} episodes ({v['to_run']} to run), projected ${v['projected_usd']:.4f}, "
                  f"cumulative ${v['cumulative_projected_usd']:.4f}, fits ${plan['cap_usd']:.2f}: {v['fits_cap']}"
                  + ("" if v["ready"] else f"  [not ready: {v['not_ready_reason'][:90]}]"))
        print(f"ratio (API / Qwen-token cost, max over the dry run): {plan['ratio_max']:.3f}; spent ${plan['spent_usd']:.4f}")
    elif a.cmd == "run":
        asyncio.run(cmd_run(a.through_tier))


if __name__ == "__main__":
    main()
