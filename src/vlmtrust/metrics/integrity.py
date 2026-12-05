"""Integrity checks on a stage's episodes before reading any result (laptop, CPU).

    python -m vlmtrust.metrics.integrity --stage grid --out results/m2

Needs results/<stage>/episodes_<tag>.jsonl, results/tool_outputs/ and results/detector_cache/owlv2_<domain>.jsonl.
Checks, each written as ok + up to 5 offending items to <out>/integrity_checks.json:
    images_are_manifest_prefix        the stage used exactly the first N manifest images per domain (D-05, D-31)
    tool_count_consistent             tool count = target-label boxes in the tool output = meta tool count;
                                      |tool count - GT| = discrepancy = k; GT = manifest; wrong_tool iff rate > 0 (D-08)
    same_detector_output_across_strategies   the detector JSON in the first user message is identical across
                                      strategies for an (image, rate): the paired design (D-03, D-12)
    answers_reparse_identically       the committed parser gives the logged answer and parse method (D-22)
    tools_used_only_where_allowed     A, B no tool; C re-query only; D re-query, zoom, OWLv2 (D-12)
    owl_event_count_equals_served_list  every logged OWLv2 count = the frozen served list re-served from the cache
                                      (D-11, D-29)
    requery_returns_same_tool_count   a re-query returned the same tool count (D-11)
plus counts: truncations, budget hits, invalid actions, no-answer reasons, flags, parse methods, calls per tool,
largest prompt, serving info. Exit code 1 if any check fails.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from vlmtrust.agent.answer import parse_answer
from vlmtrust.agent.episode import class_names_in_context
from vlmtrust.config import load_experiment, load_models, results_dir
from vlmtrust.data.build_manifest import load_manifest
from vlmtrust.detectors.owl import owl_serve_params, serve_owlv2, target_count
from vlmtrust.detectors.run_cache import load_cache
from vlmtrust.run.episode_log import read_jsonl
from vlmtrust.tools.build_tool_outputs import load_tool_outputs

ALLOWED = {"A": set(), "B": set(), "C": {"detect_objects"}, "D": {"detect_objects", "zoom_in", "second_detector"}}
STAGE_IMAGES = {"grid": "m2_images_per_domain", "full": "images_per_domain", "smoke": "smoke_images_per_domain"}


def first_user_detector_block(ep: dict) -> str | None:
    u = ep["messages"][1]["content"]
    txt = u if isinstance(u, str) else " ".join(p.get("text", "") for p in u if p["type"] == "text")
    m = re.search(r"\[\s*\{.*\}\s*\]|\[\]", txt, re.S)
    return m.group(0) if m else None


def run(stage: str) -> dict:
    cfg = load_experiment()
    tag = load_models()["qwen"]["tag"]
    eps = read_jsonl(results_dir() / stage / f"episodes_{tag}.jsonl")
    doms = sorted({e["domain"] for e in eps})
    man = {d: load_manifest(d) for d in doms}
    recs = {r["image_id"]: r for d in doms for r in man[d]}
    tos = {d: load_tool_outputs(d) for d in doms}
    checks: dict = {}

    def check(name, bad):
        checks[name] = {"ok": not bad, "n_bad": len(bad), "examples": bad[:5]}

    n_img = cfg[STAGE_IMAGES[stage]]
    check("images_are_manifest_prefix",
          [d for d in doms if sorted(r["image_id"] for r in man[d][:n_img]) != sorted({e["image_id"] for e in eps
                                                                                        if e["domain"] == d})])
    bad = []
    for e in eps:
        to = tos[e["domain"]][(e["image_id"], round(e["rate"], 4))]
        tgt = sum(1 for det in to["detections"] if det["label"] == e["target_class"])
        if not (tgt == e["tool_count"] == to["meta"]["tool_count"]
                and abs(e["tool_count"] - e["gt_count"]) == e["discrepancy"] == e["k"]
                and e["gt_count"] == recs[e["image_id"]]["gt_count"] and (e["rate"] > 0) == e["wrong_tool"]):
            bad.append(e["episode_id"])
    check("tool_count_consistent", bad)

    blocks = defaultdict(set)
    for e in eps:
        blocks[(e["image_id"], e["rate"])].add(first_user_detector_block(e))
    check("same_detector_output_across_strategies",
          [list(k) for k, v in blocks.items() if len(v) != 1 or None in v])

    owl = {}
    for d in doms:
        thr, nms = owl_serve_params(cfg, d)
        cache = load_cache("owlv2", d)
        owl[d] = {r["image_id"]: serve_owlv2(cache[r["image_id"]], thr, nms) for r in man[d][:n_img]}
    bad = []
    for e in eps:
        to = tos[e["domain"]][(e["image_id"], round(e["rate"], 4))]
        o = owl[e["domain"]][e["image_id"]] if e["strategy"] == "D" else None
        a, meth = parse_answer(e["final_text"], class_names_in_context(recs[e["image_id"]], to, o))
        if a != e["answer"] or meth != e["parse_method"]:
            bad.append([e["episode_id"], a, e["answer"], meth, e["parse_method"]])
    check("answers_reparse_identically", bad)

    perm, owl_bad, rq_bad = [], [], []
    for e in eps:
        for ev in e["events"]:
            if ev.get("tool") is not None and ev["tool"] not in ALLOWED[e["strategy"]]:
                perm.append([e["episode_id"], ev["tool"]])
            if ev.get("tool") == "second_detector" and ev.get("valid"):
                want = target_count(owl[e["domain"]][e["image_id"]], e["target_class"])
                if ev["owl_target_count"] != want:
                    owl_bad.append([e["episode_id"], ev["owl_target_count"], want])
            if ev.get("tool") == "detect_objects" and ev.get("valid") and ev.get("tool_count") != e["tool_count"]:
                rq_bad.append(e["episode_id"])
    check("tools_used_only_where_allowed", perm)
    check("owl_event_count_equals_served_list", owl_bad)
    check("requery_returns_same_tool_count", rq_bad)

    strategies = sorted({e["strategy"] for e in eps})
    counts = {
        "n_episodes": len(eps), "n_unique_episode_ids": len({e["episode_id"] for e in eps}),
        "episodes_per_domain_strategy": {f"{d}|{s}": sum(1 for e in eps if e["domain"] == d and e["strategy"] == s)
                                         for d in doms for s in strategies},
        "truncated_episodes": [e["episode_id"] for e in eps if e["truncated"]],
        "budget_hit": dict(Counter(e["strategy"] for e in eps if e["budget_hit"])),
        "invalid_actions": dict(Counter(e["strategy"] for e in eps for ev in e["events"] if not ev.get("valid"))),
        "no_answer": {e["episode_id"]: e["no_answer_reason"] for e in eps if e["answer"] is None},
        "empty_turns": sum(e["n_empty_turns"] for e in eps),
        "flags": dict(Counter(f for e in eps for f in e["flags"])),
        "parse_method": dict(Counter(e["parse_method"] for e in eps)),
        "finish_reasons": dict(Counter(t["finish_reason"] for e in eps for t in e["turns"])),
        "max_prompt_tokens_one_turn": max(t["prompt_tokens"] for e in eps for t in e["turns"] if t.get("prompt_tokens")),
        "calls_by_tool": {s: dict(sum((Counter(e["calls_by_tool"]) for e in eps if e["strategy"] == s), Counter()))
                          for s in strategies},
        "episodes_with_any_call": {s: sum(1 for e in eps if e["strategy"] == s and e["n_tool_calls"] > 0)
                                   for s in strategies},
        "serving": dict(Counter(json.dumps(e["serving"], sort_keys=True) for e in eps)),
    }
    return {"stage": stage, "all_ok": all(c["ok"] for c in checks.values()), "checks": checks, "counts": counts}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=sorted(STAGE_IMAGES))
    ap.add_argument("--out", default=None, help="output folder (default: results/analysis/<stage>)")
    a = ap.parse_args()
    res = run(a.stage)
    out = Path(a.out) if a.out else results_dir() / "analysis" / a.stage
    out.mkdir(parents=True, exist_ok=True)
    (out / "integrity_checks.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    for name, c in res["checks"].items():
        print(("OK   " if c["ok"] else "FAIL ") + name + ("" if c["ok"] else f"  ({c['n_bad']}: {c['examples']})"))
    print("INTEGRITY " + ("PASSED" if res["all_ok"] else "FAILED"))
    raise SystemExit(0 if res["all_ok"] else 1)


if __name__ == "__main__":
    main()
