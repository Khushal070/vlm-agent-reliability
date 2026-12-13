"""Integrity checks on the eight episode files (D-43 section 2, step 2): the D-32 list, extended to the GDINO and
diffusion conditions and to the second model. Writes results/final/integrity/<model>_<stage>.json; prints only pass or
fail per check.

    python -m vlmtrust.final.integrity

Checks per file (each: ok, n_bad, up to 5 examples):
    n_records_as_listed            record count = D-43 section 1
    unique_episode_ids             no id repeats
    one_model_tag, one_served_model, serving_as_listed
                                   Qwen: vLLM 0.34.0 on "Tesla T4, 15360 MiB"; Mistral: provider DeepInfra
    missing_file_empty             missing_<tag>.json: planned = logged, missing list empty (D-22)
    images_as_planned              every manifest image (main grid, baseline, GDINO); the kept edits and their source
                                   originals (diffusion, D-41)
    cell_counts_as_planned         per domain x strategy (and rate / edit type) as in D-43 section 1
    tool_count_consistent          tool count = target-label boxes = meta tool count; |tool - GT| = discrepancy;
                                   GT = manifest or edited GT; wrong_tool iff the tool count differs from GT
    same_detector_output_across_strategies   the detector block of the first user message is identical across
                                   strategies for each image and rate, GDINO image or edit (paired design)
    answers_reparse_identically    the committed parser gives the logged answer and method (D-22; yes/no parser for
                                   edit detection, D-41)
    tools_used_only_where_allowed  A, B, no-tool and edit detection none; C re-query; D re-query, zoom, OWLv2 (D-12)
    owl_event_count_equals_served_list   every logged OWLv2 count = the frozen served list (manifest cache, or
                                   owlv2_edits for diffusion; D-11, D-29)
    requery_returns_same_tool_count       (D-11)
    truncated_final_replies_as_listed     ids with finish_reason = length on the final turn = the D-43 audit list
    provider_image_cap_as_listed   Mistral main grid: the 2 ids of D-42; 0 elsewhere
    former_400_logged_once         Mistral main grid: each of the 8 former-400 ids is logged exactly once (D-42)
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

from vlmtrust.agent.answer import parse_answer
from vlmtrust.agent.episode import class_names_in_context
from vlmtrust.config import results_dir
from vlmtrust.detectors.owl import target_count
from vlmtrust.metrics.integrity import first_user_detector_block
from vlmtrust.phase4.edit_detect import parse_yes_no
from vlmtrust.final.inputs import (DOMAINS, FORMER_400, IMAGE_CAP_FLAG, INPUTS, MODELS, STRATEGIES, Context,
                                   neutral_id, read_episodes, write_json)
from vlmtrust.serve.common import read_json

ALLOWED = {"A": set(), "B": set(), "C": {"detect_objects"}, "D": {"detect_objects", "zoom_in", "second_detector"},
           "no_tool": set(), "edit_detect": set()}
SERVING = {"qwen": {"engine": "vllm", "engine_version": "0.34.0", "gpu": "Tesla T4, 15360 MiB"}}
MISTRAL_PROVIDER = ["DeepInfra"]
# D-43 section 1: truncated final replies (finish_reason = length), neutral ids
TRUNCATED = {
    ("qwen", "full"): {"B|industrial-valid-20|0.30", "B|industrial-valid-45|0.00", "B|coco-val2017-288584|0.50",
                       "B|industrial-valid-20|0.10", "B|industrial-valid-38|0.10", "B|industrial-train-71|0.10",
                       "B|industrial-train-71|0.30", "B|industrial-train-187|0.50"},
    ("qwen", "diffusion"): {"B|industrial-valid-45~control~c2|edit"},
    ("mistral", "full"): {"B|industrial-valid-20|0.50", "C|industrial-test-3|0.50"},
    ("mistral", "baseline"): {"no_tool|aerial-train-61|none", "no_tool|aerial-train-208|none"},
    ("mistral", "diffusion"): {"no_tool|aerial-test-17~control~c0|edit", "B|aerial-valid-40~stale~c1|edit"},
}
IMAGE_CAP = {("mistral", "full"): {"D|aerial-train-221|0.30", "D|industrial-valid-38|0.10"}}
MISSING_FILE = {("qwen", s): f"{s}/missing_qwen25vl7b-awq.json" for s in ("full", "baseline", "gdino", "diffusion")}
MISSING_FILE.update({("mistral", s): f"openrouter/{s}/missing_mistral-small-3.2.json"
                     for s in ("full", "baseline", "gdino", "diffusion")})


_EMPTY_LIST = re.compile(r"\[\s*\]")


def detector_block(ep: dict) -> Optional[str]:
    """The committed extractor (metrics.integrity.first_user_detector_block) matches "[{...}]" or "[]" only. An empty
    tool output is rendered as "[\\n\\n]" (GDINO found no box on 24 images), which it misses. Fallback: an empty list,
    accepted only when the logged tool count is 0, so the fallback cannot hide a non-empty block."""
    b = first_user_detector_block(ep)
    if b is not None:
        return b
    u = ep["messages"][1]["content"]
    txt = u if isinstance(u, str) else " ".join(p.get("text", "") for p in u if p["type"] == "text")
    m = _EMPTY_LIST.search(txt)
    return "[]" if m and ep.get("tool_count") == 0 else None


def _final_truncated(ep: dict) -> bool:
    turns = ep.get("turns") or []
    return bool(turns) and turns[-1].get("finish_reason") == "length"


def planned_cells(stage: str, ctx: Context) -> dict[str, int]:
    """Expected episode count per cell key (D-43 section 1)."""
    n_img = {d: len(ctx.man_by_domain[d]) for d in DOMAINS}
    out: dict[str, int] = {}
    if stage == "full":
        rates = ctx.cfg["error_rates"]
        for d in DOMAINS:
            for s in STRATEGIES:
                for r in rates:
                    out[f"{d}|{s}|{r:.2f}"] = n_img[d]
    elif stage == "baseline":
        out = {f"{d}|no_tool": n_img[d] for d in DOMAINS}
    elif stage == "gdino":
        out = {f"{d}|{s}": n_img[d] for d in DOMAINS for s in STRATEGIES}
    elif stage == "diffusion":
        kept = Counter((e["domain"], e["edit_type"]) for e in ctx.edits.values())
        sources = {d: len({e["source_image_id"] for e in ctx.edits.values() if e["domain"] == d}) for d in DOMAINS}
        for d in DOMAINS:
            for t in ("stale", "control"):
                for s in list(STRATEGIES) + ["no_tool", "edit_detect"]:
                    out[f"{d}|{s}|{t}"] = kept[(d, t)]
            out[f"{d}|edit_detect|original"] = sources[d]
    return out


def cell_key(ep: dict, stage: str, ctx: Context) -> str:
    if stage == "full":
        return f"{ep['domain']}|{ep['strategy']}|{ep['rate']:.2f}"
    if stage == "baseline":
        return f"{ep['domain']}|{ep['strategy']}"
    if stage == "gdino":
        return f"{ep['domain']}|{ep['strategy']}"
    kind = ep.get("image_kind") if ep["strategy"] == "edit_detect" else ctx.edits[ep["image_id"]]["edit_type"]
    return f"{ep['domain']}|{ep['strategy']}|{kind}"


def run_file(model: str, stage: str, ctx: Context, root: Optional[Path] = None) -> dict:
    root = root or results_dir()
    eps = read_episodes(model, stage, root)
    tag = MODELS[model]
    checks: dict = {}

    def check(name, bad):
        checks[name] = {"ok": not bad, "n_bad": len(bad), "examples": bad[:5]}

    check("n_records_as_listed", [] if len(eps) == INPUTS[(model, stage)][2] else [len(eps)])
    ids = Counter(e["episode_id"] for e in eps)
    check("unique_episode_ids", [i for i, c in ids.items() if c > 1])
    check("one_model_tag", sorted({e["model_tag"] for e in eps}) if {e["model_tag"] for e in eps} != {tag} else [])
    served = {e.get("model_served") for e in eps}
    check("one_served_model", sorted(map(str, served)) if len(served) != 1 else [])
    if model == "qwen":
        bad = [e["episode_id"] for e in eps if any(e["serving"].get(k) != v for k, v in SERVING["qwen"].items())]
    else:
        bad = [e["episode_id"] for e in eps if e.get("provider") != MISTRAL_PROVIDER]
    check("serving_as_listed", bad)
    miss = read_json(root / MISSING_FILE[(model, stage)])
    check("missing_file_empty", [] if (miss.get("missing") == [] and miss.get("planned") == miss.get("logged")
                                      == len(eps)) else [{k: miss.get(k) for k in ("planned", "logged")}])

    # images as planned
    bad = []
    if stage in ("full", "baseline", "gdino"):
        for d in DOMAINS:
            want = {r["image_id"] for r in ctx.man_by_domain[d]}
            got = {e["image_id"] for e in eps if e["domain"] == d}
            if want != got:
                bad.append([d, len(want ^ got)])
    else:
        kept = set(ctx.edits)
        sources = {e["source_image_id"] for e in ctx.edits.values()}
        agents = {e["image_id"] for e in eps if e["strategy"] != "edit_detect"}
        det = {e["image_id"] for e in eps if e["strategy"] == "edit_detect"}
        if agents != kept:
            bad.append(["agents/no_tool", len(agents ^ kept)])
        if det != kept | sources:
            bad.append(["edit_detect", len(det ^ (kept | sources))])
    check("images_as_planned", bad)

    got_cells = Counter(cell_key(e, stage, ctx) for e in eps)
    want_cells = planned_cells(stage, ctx)
    check("cell_counts_as_planned", [[k, got_cells.get(k, 0), v] for k, v in want_cells.items()
                                     if got_cells.get(k, 0) != v] + [[k, c, 0] for k, c in got_cells.items()
                                                                     if k not in want_cells])

    # tool counts
    bad = []
    for e in eps:
        if e["strategy"] in ("no_tool", "edit_detect"):
            if e["strategy"] == "no_tool" and e.get("tool_count") is not None:
                bad.append(e["episode_id"])
            continue
        if stage == "full":
            to = ctx.tos_main[e["domain"]][(e["image_id"], round(e["rate"], 4))]
            gt_ok = e["gt_count"] == ctx.man[e["image_id"]]["gt_count"]
            extra_ok = abs(e["tool_count"] - e["gt_count"]) == e["k"] and (e["rate"] > 0) == e["wrong_tool"]
        elif stage == "gdino":
            to = ctx.tos_gdino[e["domain"]][e["image_id"]]
            gt_ok = e["gt_count"] == ctx.man[e["image_id"]]["gt_count"] and e.get("rate") is None
            extra_ok = True
        else:
            ed = ctx.edits[e["image_id"]]
            to = ctx.tos_edit[e["domain"]][e["image_id"]]
            gt_ok = e["gt_count"] == ed["gt_count"] and e["tool_count"] == ctx.man[ed["source_image_id"]]["gt_count"]
            extra_ok = e["wrong_tool"] == (ed["edit_type"] == "stale") and \
                e["discrepancy"] == (1 if ed["edit_type"] == "stale" else 0)
        tgt = sum(1 for det in to["detections"] if det["label"] == e["target_class"])
        if not (tgt == e["tool_count"] == to["meta"]["tool_count"] and gt_ok and extra_ok
                and abs(e["tool_count"] - e["gt_count"]) == e["discrepancy"]
                and e["wrong_tool"] == (e["tool_count"] != e["gt_count"])):
            bad.append(e["episode_id"])
    check("tool_count_consistent", bad)

    blocks = defaultdict(set)
    for e in eps:
        if e["strategy"] in STRATEGIES:
            blocks[(e["image_id"], e.get("rate"))].add(detector_block(e))
    check("same_detector_output_across_strategies", [list(map(str, k)) for k, v in blocks.items()
                                                     if len(v) != 1 or None in v])
    committed_none = sorted({e["image_id"] for e in eps if e["strategy"] in STRATEGIES
                             and first_user_detector_block(e) is None})

    bad = []
    for e in eps:
        if e["strategy"] == "edit_detect":
            a, meth = parse_yes_no(e["final_text"])
        else:
            if stage == "diffusion":
                rec = ctx.edits[e["image_id"]]
                to = ctx.tos_edit[e["domain"]][e["image_id"]] if e["strategy"] != "no_tool" else None
                ow = ctx.owl_edit[e["image_id"]] if e["strategy"] == "D" else None
            else:
                rec = ctx.man[e["image_id"]]
                to = None if e["strategy"] == "no_tool" else (
                    ctx.tos_main[e["domain"]][(e["image_id"], round(e["rate"], 4))] if stage == "full"
                    else ctx.tos_gdino[e["domain"]][e["image_id"]])
                ow = ctx.owl_main[e["image_id"]] if e["strategy"] == "D" else None
            a, meth = parse_answer(e["final_text"], class_names_in_context(rec, to, ow))
        if a != e["answer"] or meth != e["parse_method"]:
            bad.append([e["episode_id"], a, e["answer"], meth, e["parse_method"]])
    check("answers_reparse_identically", bad)

    perm, owl_bad, rq_bad = [], [], []
    for e in eps:
        for ev in e.get("events") or []:
            if ev.get("tool") is not None and ev["tool"] not in ALLOWED[e["strategy"]]:
                perm.append([e["episode_id"], ev["tool"]])
            if ev.get("tool") == "second_detector" and ev.get("valid"):
                served_list = ctx.owl_edit[e["image_id"]] if stage == "diffusion" else ctx.owl_main[e["image_id"]]
                want = target_count(served_list, e["target_class"])
                if ev["owl_target_count"] != want:
                    owl_bad.append([e["episode_id"], ev["owl_target_count"], want])
            if ev.get("tool") == "detect_objects" and ev.get("valid") and ev.get("tool_count") != e["tool_count"]:
                rq_bad.append(e["episode_id"])
    check("tools_used_only_where_allowed", perm)
    check("owl_event_count_equals_served_list", owl_bad)
    check("requery_returns_same_tool_count", rq_bad)

    trunc = {neutral_id(e["episode_id"]) for e in eps if _final_truncated(e)}
    want_t = TRUNCATED.get((model, stage), set())
    check("truncated_final_replies_as_listed", sorted(trunc ^ want_t))
    cap = {neutral_id(e["episode_id"]) for e in eps if IMAGE_CAP_FLAG in (e.get("flags") or [])}
    check("provider_image_cap_as_listed", sorted(cap ^ IMAGE_CAP.get((model, stage), set())))
    if (model, stage) == ("mistral", "full"):
        nids = Counter(neutral_id(e["episode_id"]) for e in eps)
        check("former_400_logged_once", [i for i in FORMER_400 if nids.get(i) != 1])

    counts = {
        "n_episodes": len(eps),
        "cells": dict(sorted(got_cells.items())),
        "images_with_empty_tool_output_block": committed_none,
        "truncated_final_replies": sorted(trunc),
        "provider_image_cap": sorted(cap),
        "no_answer": dict(Counter(e.get("no_answer_reason") for e in eps if e.get("answer") is None)),
        "budget_hit": dict(Counter(e["strategy"] for e in eps if e.get("budget_hit"))),
        "invalid_actions": dict(Counter(e["strategy"] for e in eps for ev in e.get("events") or []
                                        if not ev.get("valid"))),
        "flags": dict(Counter(f for e in eps for f in e.get("flags") or [])),
        "parse_method": dict(Counter(e.get("parse_method") for e in eps)),
        "serving": dict(Counter(str(sorted((e.get("serving") or {}).items())) for e in eps)) if model == "qwen"
        else dict(Counter(str(e.get("provider")) for e in eps)),
    }
    return {"model": model, "stage": stage, "file": INPUTS[(model, stage)][0],
            "all_ok": all(c["ok"] for c in checks.values()), "checks": checks, "counts": counts}


def run_all(ctx: Context, out_dir: Path, root: Optional[Path] = None) -> dict[str, bool]:
    status = {}
    for (model, stage) in INPUTS:
        res = run_file(model, stage, ctx, root)
        write_json(out_dir / "integrity" / f"{model}_{stage}.json", res)
        status[f"{model}_{stage}"] = res["all_ok"]
        print(f"{'PASS' if res['all_ok'] else 'FAIL'}  {model}_{stage}")
        for name, c in res["checks"].items():
            print(f"    {'pass' if c['ok'] else 'FAIL'}  {name}")
    return status


def main() -> None:
    from vlmtrust.final.inputs import assert_hashes, load_context

    assert_hashes()
    ctx = load_context()
    status = run_all(ctx, results_dir() / "final")
    print("INTEGRITY " + ("PASSED" if all(status.values()) else "FAILED"))
    raise SystemExit(0 if all(status.values()) else 1)


if __name__ == "__main__":
    main()
