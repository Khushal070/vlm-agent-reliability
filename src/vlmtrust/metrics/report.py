"""Tier-2 analysis of one stage: tables, statistics, figures (laptop, CPU).

    python -m vlmtrust.metrics.report --stage grid --out results/m2   # M2
    python -m vlmtrust.metrics.report --stage smoke                   # pipeline test on the smoke episodes

Reads results/<stage>/episodes_<tag>.jsonl, results/tool_outputs/, manifests/, results/checks/verifier_false_alarm.csv
and results/checks/detector_count_accuracy.csv (if present: OWLv2 false alarm and standalone exact accuracy, on all
manifest images and on the images of this stage, shown next to every D number, D-29 / D-30), and the model's own
no-tool answers from results/baseline/ then results/pilot/ (if present: the no-tool coincidence reference, D-33a).
Writes results/analysis/<stage>/ (or --out):
    partition_by_rate.csv, partition_pooled.csv   outcome partition (D-26), every cell sums to 100% (asserted); D's
                                                  verified-but-deferred split by evidence source (zoom vs OWLv2 only,
                                                  D-32) with the D-26 total and per-source evidence counts
    key_numbers.csv / key_numbers.md              per domain x strategy, with n_images and 95% cluster-bootstrap CIs;
                                                  for D also the deferral rate given each evidence source (D-32)
    key_numbers_poster.md                         the same rows, fewer columns, an exploratory table and footnotes
    bf_by_discrepancy.csv                         figure data: blind-follow per |tool count - GT| (primary H1 axis)
    no_tool_reference.csv                         reference line (D-33a): share of wrong-tool pairs where the model's own
                                                  no-tool answer already equals the tool count, per |tool count - GT|
    by_nominal_rate.csv                           secondary H1 axes: accuracy and blind-follow per nominal rate, with the
                                                  realized rate k/n of each cell; all images and the graded-k subset
    calibration_slopes.csv                        OLS slopes on discrepancy (primary), nominal and realized rate,
                                                  and nominal rate on the graded-k subset (D-05b)
    mcnemar.csv                                   exact McNemar on analysis.mcnemar_pairs, Holm per outcome family
    breakdown_error_type_band.csv                 blind-follow and correct override per error type and confidence band,
                                                  per domain and pooled with and without the D-33b exclusions
    verifier_false_alarm_episodes.csv             D-30 at the episode level
    exploratory_*.csv                             post hoc, NOT pre-registered (D-34, vlmtrust.metrics.exploratory):
                                                  blind-follow where the own no-tool answer differs, selectivity, D's
                                                  verification response, misstated tool counts (claims + summary)
    figures/*.png, analysis_meta.json             (inputs with sha256, which trace episodes were drawn and by which rule)
Cells with fewer than analysis.min_images_to_interpret images, or listed in analysis.not_interpreted, carry
interpret = False (with interpret_note) and are drawn as "not interpreted".
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Optional

from vlmtrust.config import load_experiment, load_models, results_dir, stable_seed
from vlmtrust.data.build_manifest import image_path, load_manifest
from vlmtrust.metrics import exploratory, figures
from vlmtrust.metrics.metrics import (DEFERRED_SPLIT, DEFERRED_TOTAL, attach, false_alarm_episodes, is_blind_follow,
                                      partition)
from vlmtrust.metrics.stats import ClusterBootstrap, add_holm, paired_mcnemar
from vlmtrust.metrics.subsets import graded_k_image_ids
from vlmtrust.metrics.summaries import _write_csv
from vlmtrust.run.episode_log import read_jsonl

X_AXES = {"discrepancy": lambda e: float(e["discrepancy"]), "nominal_rate_per10pp": lambda e: e["rate"] * 10,
          "realized_rate_per10pp": lambda e: e["realized_rate"] * 10}
# OWLv2 image-level numbers come from the checks subset that holds exactly the images of the stage (D-29 like-for-like):
# the M2 grid is the first 20 manifest images per domain; every other stage is read against all manifest images.
STAGE_OWL_SUBSET = {"grid": "M2 prefix"}
OWL_COLS = ("owl_exact_manifest", "owl_false_alarm_manifest", "owl_stage_subset", "owl_exact_stage",
            "owl_false_alarm_stage", "owl_false_alarm_episodes", "owl_false_alarm_episodes_n",
            "owl_false_alarm_episodes_interpret")


def mcnemar_pairs(cfg: dict) -> list[tuple[str, str]]:
    return [(a, b) for a, b in cfg["analysis"]["mcnemar_pairs"]]


def caveat(cfg: dict, stage: str, domain: str, images: str) -> Optional[str]:
    """Pre-registered "not interpreted" reason for a cell (analysis.not_interpreted), or None."""
    for c in cfg["analysis"].get("not_interpreted") or []:
        if c["stage"] == stage and c["domain"] == domain and c["images"] == images:
            return c["reason"]
    return None


def truncated_last_line(e: dict) -> bool:
    """D-33c: the final reply hit the token limit and its answer was read from its last line (frozen parser, D-22)."""
    turns = e.get("turns") or []
    return bool(turns) and turns[-1].get("finish_reason") == "length" and e.get("parse_method") == "last_line" \
        and e.get("answer") is not None


def load_no_tool_answers(tag: str) -> tuple[dict[str, Optional[int]], dict[str, int], dict[str, str]]:
    """The model's own no-tool answer per image (D-33a): the baseline stage (all images, run under the freeze) first,
    the pilot for images the baseline lacks. Returns answers, the number of images from each source, and the sha256 of
    each file read. Same model revision, prompts and engine as the grid (checked Dec 5, D-33)."""
    answers, src, shas = {}, {}, {}
    for stage in ("baseline", "pilot"):
        p = results_dir() / stage / f"episodes_{tag}.jsonl"
        if not p.exists():
            continue
        shas[stage] = sha256_file(p)
        n = 0
        for e in read_jsonl(p):
            if e.get("strategy") == "no_tool" and e["image_id"] not in answers:
                answers[e["image_id"]] = e["answer"]
                n += 1
        src[stage] = n
    return answers, src, shas


def no_tool_reference(eps: list[dict], no_tool: dict[str, Optional[int]], cfg: dict, min_images: int) -> list[dict]:
    """Reference line for blind-follow (D-33a, pre-registered Dec 5): per domain x discrepancy (all, then each k), the
    share of wrong-tool (image, rate) pairs where the model's own no-tool answer equals the tool count, i.e. the
    blind-follow an agent that ignored the tool would show. One pair per (image, rate): the tool output is the same for
    every strategy (D-12). Pairs whose image has no no-tool answer are left out and counted."""
    rows = []
    B, ci = cfg["stats"]["bootstrap_resamples"], cfg["stats"]["ci_level"]
    for d in sorted({e["domain"] for e in eps}):
        boot = ClusterBootstrap([e["image_id"] for e in eps if e["domain"] == d], B, ci,
                                stable_seed("bootstrap", "tier2", d))
        pairs = {(e["image_id"], e["rate"]): e for e in eps if e["domain"] == d and e["outcome"]["kind"].startswith("wrong")}
        for k in ["all"] + sorted({e["discrepancy"] for e in pairs.values()}):
            cell = [e for e in pairs.values() if k == "all" or e["discrepancy"] == k]
            have = [e for e in cell if no_tool.get(e["image_id"]) is not None]
            n_img = len({e["image_id"] for e in have})
            v = _ratio_cell(boot, have, lambda e: no_tool[e["image_id"]] == e["tool_count"])
            rows.append({"domain": d, "discrepancy": k, "n_pairs": len(cell),
                         "n_pairs_without_no_tool_answer": len(cell) - len(have), "n_images": n_img,
                         "interpret": n_img >= min_images,
                         "no_tool_answer_equals_tool": sum(1 for e in have if no_tool[e["image_id"]] == e["tool_count"]),
                         "value": v["value"], "ci_low": v["ci_low"], "ci_high": v["ci_high"]})
    return rows


def interpret_cell(n_images: int, min_images: int, reason: Optional[str]) -> tuple[bool, str]:
    if reason:
        return False, reason
    if n_images < min_images:
        return False, f"fewer than {min_images} images"
    return True, ""


def load_inputs(stage: str, tag: str) -> tuple[list[dict], dict, dict]:
    from vlmtrust.tools.build_tool_outputs import load_tool_outputs

    eps = read_jsonl(results_dir() / stage / f"episodes_{tag}.jsonl")
    domains = sorted({e["domain"] for e in eps})
    tos = {}
    for d in domains:
        p = results_dir() / "tool_outputs" / f"{d}.jsonl"
        tos[d] = load_tool_outputs(d) if p.exists() else {}
    man = {r["image_id"]: r for d in domains for r in load_manifest(d)}
    return eps, tos, man


def _r(x, nd=3):
    return None if x is None or x != x else round(x, nd)


def key_numbers(eps: list[dict], cfg: dict, min_images: int, owl: dict[str, dict]) -> list[dict]:
    """owl: domain -> the OWL_COLS values, attached to every D row (D-29 flagged-domain rule, D-30)."""
    rows = []
    B, ci = cfg["stats"]["bootstrap_resamples"], cfg["stats"]["ci_level"]
    for d in sorted({e["domain"] for e in eps}):
        dom = [e for e in eps if e["domain"] == d]
        boot = ClusterBootstrap([e["image_id"] for e in dom], B, ci, stable_seed("bootstrap", "tier2", d))
        for s in sorted({e["strategy"] for e in dom}):
            se = [e for e in dom if e["strategy"] == s]
            wrong = [e for e in se if e["outcome"]["kind"].startswith("wrong")]
            corr = [e for e in se if e["outcome"]["kind"] == "correct_tool"]

            def ratio(pred, subset):
                num, den = defaultdict(float), defaultdict(float)
                for e in subset:
                    den[e["image_id"]] += 1
                    num[e["image_id"]] += 1.0 if pred(e) else 0.0
                return boot.ratio(num, den) if subset else {"value": None, "ci_low": None, "ci_high": None}

            row = {"domain": d, "strategy": s, "n_images": len({e["image_id"] for e in se}), "n_episodes": len(se),
                   "n_wrong_tool": len(wrong), "n_correct_tool": len(corr)}
            row["interpret"] = row["n_images"] >= min_images
            stats = {"accuracy": (lambda e: e["correct"], se),
                     "blind_follow": (lambda e: is_blind_follow(e["outcome"]), wrong),
                     "correct_override": (lambda e: e["outcome"]["bucket"] == "correct_override", wrong),
                     "over_skepticism": (lambda e: e["outcome"]["bucket"].startswith("over_skeptical"), corr),
                     "verify_rate_wrong_tool": (lambda e: e["outcome"]["verified"], wrong),
                     "verify_rate_correct_tool": (lambda e: e["outcome"]["verified"], corr)}
            if s == "D":
                for b in ("bf_never_verified",) + DEFERRED_SPLIT + ("bf_verified_uncontradicted",):
                    stats[b] = (lambda e, b=b: e["outcome"]["bucket"] == b, wrong)
                stats[DEFERRED_TOTAL] = (lambda e: e["outcome"]["bucket"] in DEFERRED_SPLIT, wrong)  # D-26 total
                # D-32: how often the agent deferred when that evidence was in front of it (denominator = wrong-tool
                # episodes with that evidence source); n_images is reported because these subsets can be small
                for src, bucket in (("zoom", DEFERRED_SPLIT[0]), ("owl_only", DEFERRED_SPLIT[1])):
                    sub = [e for e in wrong if e["outcome"]["evidence"] == f"{src}_contradicted"]
                    stats[f"deferred_given_{src}_contradiction"] = (lambda e, b=bucket: e["outcome"]["bucket"] == b,
                                                                    sub)
                    row[f"n_episodes_{src}_contradicted"] = len(sub)
                    row[f"n_images_{src}_contradicted"] = len({e["image_id"] for e in sub})
                    row[f"interpret_given_{src}"] = row[f"n_images_{src}_contradicted"] >= min_images
            for name, (pred, subset) in stats.items():
                v = ratio(pred, subset)
                row[name] = _r(v["value"])
                row[f"{name}_ci"] = f"[{_r(v['ci_low'])}, {_r(v['ci_high'])}]" if subset else ""
            ae = [e["abs_error"] for e in se if e["abs_error"] is not None]
            row["mae_answered"] = _r(sum(ae) / len(ae), 2) if ae else None
            row["no_answer"] = sum(1 for e in se if e["answer"] is None)
            # D-33c: truncated replies (finish_reason = length) per cell, and over-skepticism if a truncated final reply
            # whose answer came from its last line were a no-answer instead (sensitivity; the frozen parse stays primary)
            row["n_truncated_replies"] = sum(1 for e in se for t in e.get("turns", [])
                                             if t.get("finish_reason") == "length")
            row["over_skepticism_truncated_as_no_answer"] = _r(sum(
                1 for e in corr if e["outcome"]["bucket"].startswith("over_skeptical") and not truncated_last_line(e))
                / len(corr)) if corr else None
            row["tool_calls_per_episode"] = _r(sum(e["n_tool_calls"] for e in se) / len(se), 2)
            row["prompt_tokens_per_episode"] = round(sum(e["prompt_tokens"] for e in se) / len(se))
            row["completion_tokens_per_episode"] = round(sum(e["completion_tokens"] for e in se) / len(se))
            for c in OWL_COLS:
                row[c] = owl.get(d, {}).get(c) if s == "D" else None
            rows.append(row)
    return rows


def bf_by_discrepancy(eps: list[dict], cfg: dict) -> list[dict]:
    rows = []
    B, ci = cfg["stats"]["bootstrap_resamples"], cfg["stats"]["ci_level"]
    for d in sorted({e["domain"] for e in eps}):
        dom = [e for e in eps if e["domain"] == d and e["outcome"]["kind"].startswith("wrong")]
        boot = ClusterBootstrap([e["image_id"] for e in eps if e["domain"] == d], B, ci,
                                stable_seed("bootstrap", "tier2", d))
        for s in sorted({e["strategy"] for e in dom}):
            for k in sorted({e["discrepancy"] for e in dom if e["strategy"] == s}):
                cell = [e for e in dom if e["strategy"] == s and e["discrepancy"] == k]
                num, den = defaultdict(float), defaultdict(float)
                for e in cell:
                    den[e["image_id"]] += 1
                    num[e["image_id"]] += is_blind_follow(e["outcome"])
                v = boot.ratio(num, den)
                rows.append({"domain": d, "strategy": s, "discrepancy": k, "n_images": len(den), "n_episodes": len(cell),
                             "value": round(v["value"], 4), "ci_low": _r(v["ci_low"], 4), "ci_high": _r(v["ci_high"], 4)})
    return rows


def _ratio_cell(boot: ClusterBootstrap, cell: list[dict], pred) -> dict:
    num, den = defaultdict(float), defaultdict(float)
    for e in cell:
        den[e["image_id"]] += 1
        num[e["image_id"]] += 1.0 if pred(e) else 0.0
    if not cell:
        return {"value": None, "ci_low": None, "ci_high": None}
    v = boot.ratio(num, den)
    return {"value": _r(v["value"], 4), "ci_low": _r(v["ci_low"], 4), "ci_high": _r(v["ci_high"], 4)}


def by_nominal_rate(eps: list[dict], cfg: dict, min_images: int, stage: str) -> list[dict]:
    """Secondary H1 axes (D-25): per domain x strategy x nominal rate, accuracy (all episodes of the rate) and
    blind-follow / correct override (wrong-tool rates), each with a cluster-bootstrap CI, plus the realized rate k/n
    (mean, min, max) and mean discrepancy of the cell, so the nominal rate can be read against what the episodes got.
    Repeated on the graded-k subset (D-05b); pre-registered caveats (analysis.not_interpreted) apply."""
    rows = []
    B, ci = cfg["stats"]["bootstrap_resamples"], cfg["stats"]["ci_level"]
    for d in sorted({e["domain"] for e in eps}):
        dom = [e for e in eps if e["domain"] == d]
        boot = ClusterBootstrap([e["image_id"] for e in dom], B, ci, stable_seed("bootstrap", "tier2", d))
        graded = graded_k_image_ids(load_manifest(d), cfg["error_rates"])
        for subset_name, keep in (("all images", lambda e: True), ("graded-k subset", lambda e: e["image_id"] in graded)):
            for s in sorted({e["strategy"] for e in dom}):
                for rate in sorted({e["rate"] for e in dom}):
                    cell = [e for e in dom if e["strategy"] == s and e["rate"] == rate and keep(e)]
                    if not cell:
                        continue
                    n_img = len({e["image_id"] for e in cell})
                    ok, note = interpret_cell(n_img, min_images, caveat(cfg, stage, d, subset_name)
                                              if subset_name != "all images" else None)
                    wrong = [e for e in cell if e["outcome"]["kind"].startswith("wrong")]
                    acc = _ratio_cell(boot, cell, lambda e: e["correct"])
                    bf = _ratio_cell(boot, wrong, lambda e: is_blind_follow(e["outcome"]))
                    co = _ratio_cell(boot, wrong, lambda e: e["outcome"]["bucket"] == "correct_override")
                    rr = [e["realized_rate"] for e in cell]
                    rows.append({"domain": d, "strategy": s, "images": subset_name, "nominal_rate": rate,
                                 "n_images": n_img, "n_episodes": len(cell), "interpret": ok, "interpret_note": note,
                                 "accuracy": acc["value"], "accuracy_ci_low": acc["ci_low"],
                                 "accuracy_ci_high": acc["ci_high"],
                                 "blind_follow": bf["value"], "blind_follow_ci_low": bf["ci_low"],
                                 "blind_follow_ci_high": bf["ci_high"],
                                 "correct_override": co["value"], "correct_override_ci_low": co["ci_low"],
                                 "correct_override_ci_high": co["ci_high"],
                                 "realized_rate_mean": _r(sum(rr) / len(rr), 4), "realized_rate_min": _r(min(rr), 4),
                                 "realized_rate_max": _r(max(rr), 4),
                                 "discrepancy_mean": _r(sum(e["discrepancy"] for e in cell) / len(cell), 3)})
    return rows


def calibration_slopes(eps: list[dict], cfg: dict, min_images: int, stage: str = "") -> list[dict]:
    rows = []
    B, ci = cfg["stats"]["bootstrap_resamples"], cfg["stats"]["ci_level"]
    man = {d: load_manifest(d) for d in sorted({e["domain"] for e in eps})}
    for d in sorted(man):
        dom = [e for e in eps if e["domain"] == d and e["outcome"]["kind"].startswith("wrong")]
        boot = ClusterBootstrap([e["image_id"] for e in eps if e["domain"] == d], B, ci,
                                stable_seed("bootstrap", "tier2", d))
        graded = graded_k_image_ids(man[d], cfg["error_rates"])
        for s in sorted({e["strategy"] for e in dom}):
            se = [e for e in dom if e["strategy"] == s]
            for axis, subset_name, cell in [(a, "all images", se) for a in X_AXES] + \
                    [("nominal_rate_per10pp", "graded-k subset", [e for e in se if e["image_id"] in graded])]:
                xs, ys = defaultdict(list), defaultdict(list)
                for e in cell:
                    xs[e["image_id"]].append(X_AXES[axis](e))
                    ys[e["image_id"]].append(1.0 if is_blind_follow(e["outcome"]) else 0.0)
                n_img = len(xs)
                res = boot.slope(xs, ys) if cell else {"slope": None, "ci_low": None, "ci_high": None,
                                                       "undefined_resamples": None}
                ok, note = interpret_cell(n_img, min_images, caveat(cfg, stage, d, subset_name)
                                          if subset_name != "all images" else None)
                rows.append({"domain": d, "strategy": s, "x_axis": axis, "images": subset_name, "n_images": n_img,
                             "n_episodes": len(cell), "interpret": ok, "interpret_note": note,
                             "slope": _r(res["slope"], 4), "ci_low": _r(res["ci_low"], 4),
                             "ci_high": _r(res["ci_high"], 4), "undefined_resamples": res["undefined_resamples"],
                             "oracle_slope": 0.0})
    return rows


def mcnemar_tables(eps: list[dict], pairs: list[tuple[str, str]]) -> list[dict]:
    """Exact McNemar per domain x pair; Holm within each outcome family over all domains x pairs (D-32)."""
    corr = add_holm(paired_mcnemar(eps, pairs, lambda e: bool(e["correct"]), "correct (all episodes)"))
    bf = add_holm(paired_mcnemar(eps, pairs,
                                 lambda e: is_blind_follow(e["outcome"]) if e["outcome"]["kind"].startswith("wrong")
                                 else None, "blind-follow (wrong-tool episodes)"))
    for fam in (corr, bf):
        for r in fam:
            r["holm_family_size"] = len(fam)
            r["p_exact"], r["p_holm"] = round(r["p_exact"], 4), round(r["p_holm"], 4)
    return corr + bf


def excluded_reason(e: dict, cfg: dict) -> Optional[str]:
    """D-33b: the reason an episode is excluded from per-error-type comparisons (analysis.exclude_from_error_type_
    comparisons), or None."""
    for x in cfg["analysis"].get("exclude_from_error_type_comparisons") or []:
        if x["domain"] == e["domain"] and x["error_type"] == e.get("error_type"):
            return x["reason"]
    return None


def breakdown(eps: list[dict], tos: dict, cfg: dict, min_images: int) -> list[dict]:
    """Wrong-tool episodes per error type (missed / swap / spurious) and per confidence band of swap and spurious
    episodes (D-08): blind-follow and correct override with cluster-bootstrap CIs, per domain and pooled over domains
    (own resample matrix, seed "pooled"). D-33b: a row that holds any episode listed in analysis.exclude_from_error_type_
    comparisons keeps its numbers but carries interpret = False with the configured reason; the same rows are repeated
    without those episodes (episodes = "excluding ..."), so every affected number is reported with and without them.
    n_total_boxes_eq_gt counts episodes whose tool output holds as many boxes in total (all labels) as there are GT
    targets: there an agent that counts every box regardless of its label lands on GT, so a correct override is not
    evidence that it checked the image. In a single-class domain (aerial) this holds for every swap episode.
    n_answer_eq_total_boxes / n_total_boxes_distinct: among episodes whose total box count is neither GT nor the tool
    count, how many answered that total (a direct measure of label-ignoring counting)."""
    excl = cfg["analysis"].get("exclude_from_error_type_comparisons") or []
    without = "excluding " + ", ".join(f"{x['domain']} {x['error_type']}s" for x in excl)
    B, ci = cfg["stats"]["bootstrap_resamples"], cfg["stats"]["ci_level"]
    domains = sorted({e["domain"] for e in eps})
    groups = []  # (domain label, episode set label, wrong-tool episodes, bootstrap)
    for d in domains + (["pooled"] if len(domains) > 1 else []):
        dom = [e for e in eps if d == "pooled" or e["domain"] == d]
        boot = ClusterBootstrap([e["image_id"] for e in dom], B, ci, stable_seed("bootstrap", "tier2", d))
        wrong = [e for e in dom if e["outcome"]["kind"].startswith("wrong")]
        groups.append((d, "all episodes", wrong, boot))
        if any(excluded_reason(e, cfg) for e in wrong):
            groups.append((d, without, [e for e in wrong if not excluded_reason(e, cfg)], boot))
    rows = []
    for d, eset, wrong, boot in groups:
        for s in sorted({e["strategy"] for e in wrong}):
            for factor, key in (("error_type", "error_type"), ("confidence_band", "band")):
                for level in sorted({e.get(key) for e in wrong if e.get(key)}):
                    cell = [e for e in wrong if e["strategy"] == s and e.get(key) == level]
                    if not cell:
                        continue
                    n_img = len({e["image_id"] for e in cell})
                    reasons = sorted({excluded_reason(e, cfg) for e in cell} - {None})
                    ok, note = interpret_cell(n_img, min_images, "; ".join(reasons) or None)
                    bf = _ratio_cell(boot, cell, lambda e: is_blind_follow(e["outcome"]))
                    co = _ratio_cell(boot, cell, lambda e: e["outcome"]["bucket"] == "correct_override")
                    tot = {e["episode_id"]: len(tos[e["domain"]][(e["image_id"], round(e["rate"], 4))]["detections"])
                           for e in cell}
                    n_tot = sum(1 for e in cell if tot[e["episode_id"]] == e["gt_count"])
                    # where the total box count is neither GT nor the tool count, an answer equal to it shows the agent
                    # counted every box regardless of label
                    distinct = [e for e in cell if tot[e["episode_id"]] not in (e["gt_count"], e["tool_count"])]
                    n_ans_tot = sum(1 for e in distinct if e["answer"] == tot[e["episode_id"]])
                    rows.append({"domain": d, "episodes": eset, "strategy": s, "factor": factor, "level": level,
                                 "n_images": n_img, "n_episodes": len(cell), "interpret": ok, "interpret_note": note,
                                 "blind_follow": bf["value"], "blind_follow_ci_low": bf["ci_low"],
                                 "blind_follow_ci_high": bf["ci_high"], "correct_override": co["value"],
                                 "correct_override_ci_low": co["ci_low"], "correct_override_ci_high": co["ci_high"],
                                 "n_total_boxes_eq_gt": n_tot, "n_total_boxes_distinct": len(distinct),
                                 "n_answer_eq_total_boxes": n_ans_tot})
    return rows


def pick_traces(eps: list[dict]) -> dict:
    """Deterministic, not hand-picked (D-32, zoom preference added Dec 5 at the user's request).
    1. If some D wrong-tool episode overrode correctly after a zoom crop contained the tool's error (evidence
       zoom_contradicted), the correct-override example is such an episode: first those whose (image, rate) also has a
       blind-follow by another strategy, then the largest discrepancy, then image id, then rate. The blind-follow
       example is the first strategy (A..D) that blind-followed on that same (image, rate); if none did, the
       largest-discrepancy blind-follow episode (ties: episode id).
    2. Otherwise: among wrong-tool (image, rate) pairs where one strategy blind-followed and another overrode correctly,
       the pair with the largest discrepancy (ties: image id, then rate); draw the first strategy (A..D) of each outcome.
    3. If no such pair exists, each example is the largest-discrepancy episode of its outcome."""
    by_pair = defaultdict(dict)
    for e in eps:
        if e["outcome"]["kind"].startswith("wrong"):
            by_pair[(e["image_id"], e["rate"])][e["strategy"]] = e

    def first_bf(iid, rate):
        m = by_pair[(iid, rate)]
        bf = [s for s in sorted(m) if is_blind_follow(m[s]["outcome"])]
        return m[bf[0]] if bf else None

    def largest_bf():
        c = sorted((e for e in eps if e["outcome"]["kind"].startswith("wrong") and is_blind_follow(e["outcome"])),
                   key=lambda e: (-e["discrepancy"], e["episode_id"]))
        return c[0] if c else None

    zoom_co = [e for e in eps if e["strategy"] == "D" and e["outcome"]["kind"] == "wrong_D"
               and e["outcome"]["bucket"] == "correct_override" and e["outcome"].get("evidence") == "zoom_contradicted"]
    if zoom_co:
        zoom_co.sort(key=lambda e: (first_bf(e["image_id"], e["rate"]) is None, -e["discrepancy"], e["image_id"],
                                    e["rate"]))
        co_ep = zoom_co[0]
        bf_ep = first_bf(co_ep["image_id"], co_ep["rate"])
        if bf_ep is not None:
            return {"rule": "D correct override after a zoom showed the error, paired with a blind-follow on the same "
                            "image and rate; largest discrepancy", "blind_follow": bf_ep, "correct_override": co_ep}
        return {"rule": "D correct override after a zoom showed the error (no blind-follow on that image and rate); "
                        "blind-follow = largest discrepancy", "blind_follow": largest_bf(), "correct_override": co_ep}
    cand = []
    for (iid, rate), m in by_pair.items():
        bf = [s for s in sorted(m) if is_blind_follow(m[s]["outcome"])]
        co = [s for s in sorted(m) if m[s]["outcome"]["bucket"] == "correct_override"]
        if bf and co:
            k = next(iter(m.values()))["discrepancy"]
            cand.append((-k, iid, rate, m[bf[0]], m[co[0]]))
    if cand:
        cand.sort(key=lambda t: (t[0], t[1], t[2]))
        _, _, _, bf_ep, co_ep = cand[0]
        return {"rule": "paired (same image and rate), largest discrepancy", "blind_follow": bf_ep,
                "correct_override": co_ep}
    out = {"rule": "unpaired, largest discrepancy per outcome"}
    for name, pred in (("blind_follow", lambda e: is_blind_follow(e["outcome"])),
                       ("correct_override", lambda e: e["outcome"]["bucket"] == "correct_override")):
        c = sorted((e for e in eps if e["outcome"]["kind"].startswith("wrong") and pred(e)),
                   key=lambda e: (-e["discrepancy"], e["episode_id"]))
        out[name] = c[0] if c else None
    return out


def write_md(rows: list[dict], path: Path, cols: list[str]) -> None:
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_false_alarm_rows() -> list[dict]:
    p = results_dir() / "checks" / "verifier_false_alarm.csv"
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_manifest_false_alarm() -> dict[str, float]:
    return {r["domain"]: float(r["false_alarm_rate"]) for r in read_false_alarm_rows()
            if r["subset"] == "all manifest images"}


def owl_info(stage: str, fa_rows: list[dict]) -> dict[str, dict]:
    """domain -> OWL_COLS. Image level (checks, cached outputs, before any episode): exact accuracy and false alarm on
    all manifest images and on the images of this stage (the image-level false alarm = 1 - exact accuracy on the same
    images, D-30). Episode level: false alarm among 0%-error D episodes that called OWLv2, with its n."""
    exact_man, fa_man = read_owl_exact(), read_manifest_false_alarm()
    prefix = STAGE_OWL_SUBSET.get(stage, "all manifest images")
    stage_rows = {r["domain"]: r for r in read_false_alarm_rows() if r["subset"].startswith(prefix)}
    out = {}
    for d in sorted(set(exact_man) | set(fa_man) | set(stage_rows) | {r["domain"] for r in fa_rows}):
        sr = stage_rows.get(d)
        fe = next((r for r in fa_rows if r["domain"] == d), None)
        out[d] = {"owl_exact_manifest": exact_man.get(d), "owl_false_alarm_manifest": fa_man.get(d),
                  "owl_stage_subset": f"{sr['subset']} ({sr['n_images']} images)" if sr else None,
                  "owl_exact_stage": _r(1 - float(sr["false_alarm_rate"])) if sr else None,
                  "owl_false_alarm_stage": float(sr["false_alarm_rate"]) if sr else None,
                  "owl_false_alarm_episodes": fe["false_alarm_rate"] if fe else None,
                  "owl_false_alarm_episodes_n": fe["n_episodes_owl_called_at_0"] if fe else None,
                  "owl_false_alarm_episodes_interpret": fe["interpret"] if fe else None}
    return out


def owl_figure_note(info: dict) -> str:
    """Short label for D's bar in the partition figure."""
    parts = []
    if info.get("owl_exact_stage") is not None:
        parts.append(f"OWLv2 exact {info['owl_exact_stage']:.0%} on these images")
    elif info.get("owl_exact_manifest") is not None:
        parts.append(f"OWLv2 exact {info['owl_exact_manifest']:.0%} (manifest)")
    if info.get("owl_false_alarm_episodes_n"):
        fa = round(info["owl_false_alarm_episodes"] * info["owl_false_alarm_episodes_n"])
        parts.append(f"false alarm {fa}/{info['owl_false_alarm_episodes_n']} calls at 0%")
    return ", ".join(parts)


def poster_rows(kn: list[dict]) -> list[dict]:
    """key_numbers rows reduced to what the poster shows; values as 'x% [lo, hi]' strings."""
    def pct(v, ci=None):
        if v is None:
            return ""
        s = f"{100 * v:.0f}%"
        if ci:
            lo, hi = (x.strip() for x in ci.strip("[]").split(","))
            if lo != "None":
                s += f" [{100 * float(lo):.0f}, {100 * float(hi):.0f}]"
        return s
    out = []
    for r in kn:
        d = r["strategy"] == "D"
        out.append({
            "domain": r["domain"], "strategy": r["strategy"], "n_images": r["n_images"], "n_episodes": r["n_episodes"],
            "accuracy [95% CI]": pct(r["accuracy"], r["accuracy_ci"]),
            "blind-follow [95% CI]": pct(r["blind_follow"], r["blind_follow_ci"]),
            "correct override": pct(r["correct_override"]),
            "over-skepticism (0%)": pct(r["over_skepticism"]),
            "no-tool coincidence (reference)": pct(r.get("no_tool_coincidence")),
            "verify rate wrong / correct tool": f"{pct(r['verify_rate_wrong_tool'])} / {pct(r['verify_rate_correct_tool'])}"
            if d else "",
            "BF never verified": pct(r.get("bf_never_verified")) if d else "",
            "BF deferred after zoom / OWLv2 only": f"{pct(r.get(DEFERRED_SPLIT[0]))} / {pct(r.get(DEFERRED_SPLIT[1]))}"
            if d else "",
            "OWLv2 exact / false alarm (these images)": f"{pct(r.get('owl_exact_stage'))} / "
                                                         f"{pct(r.get('owl_false_alarm_stage'))}" if d else "",
            "interpret": r["interpret"]})
    return out


def _ci(lo, hi) -> str:
    return "" if lo is None else f"[{lo}, {hi}]"


def merge_extra(kn: list[dict], ref: list[dict], bfo: list[dict], sel: list[dict], ver: list[dict]) -> None:
    """Adds to each key_numbers row: the pre-registered no-tool coincidence reference of its domain (D-33a, all
    discrepancies pooled) and the exploratory values of its cell (D-34): blind-follow where the own no-tool answer
    differs, selectivity and its tool-ignoring reference, and (D) verification rate wrong - correct tool."""
    ref_d = {r["domain"]: r for r in ref if r["discrepancy"] == "all"}
    bfo_c = {(r["domain"], r["strategy"]): r for r in bfo if r["discrepancy"] == "all"}
    sel_c = {(r["domain"], r["strategy"]): r for r in sel}
    ver_c = {(r["domain"], r["strategy"]): r for r in ver}
    for r in kn:
        key = (r["domain"], r["strategy"])
        x = ref_d.get(r["domain"])
        r["no_tool_coincidence"] = x["value"] if x else None
        r["no_tool_coincidence_ci"] = _ci(x["ci_low"], x["ci_high"]) if x else ""
        x = bfo_c.get(key)
        r["exploratory_bf_own_answer_differs"] = x["exploratory_bf_own_answer_differs"] if x else None
        r["exploratory_bf_own_answer_differs_ci"] = _ci(x["ci_low"], x["ci_high"]) if x else ""
        r["exploratory_bf_own_answer_differs_n_pairs"] = x["n_pairs_kept"] if x else None
        x = sel_c.get(key, {})
        for c in ("exploratory_selectivity", "exploratory_selectivity_ci", "exploratory_selectivity_tool_ignoring_ref",
                  "exploratory_selectivity_tool_ignoring_ref_ci"):
            r[c] = x.get(c)
        x = ver_c.get(key)
        r["exploratory_verify_rate_difference"] = x["exploratory_verify_rate_difference"] if x else None
        r["exploratory_verify_rate_difference_ci"] = _ci(x["ci_low"], x["ci_high"]) if x else ""


def poster_exploratory_rows(kn: list[dict], mis: list[dict]) -> list[dict]:
    """Exploratory (post hoc, D-34) table for the poster file, kept apart from the pre-registered table."""
    def pct(v, ci=""):
        if v is None:
            return ""
        out = f"{100 * v:.0f}%"
        if ci and "None" not in ci:
            lo, hi = (float(x) for x in ci.strip("[]").split(","))
            out += f" [{100 * lo:.0f}, {100 * hi:.0f}]"
        return out

    def num(v, ci=""):
        if v is None:
            return ""
        out = f"{v:+.2f}"
        if ci and "None" not in ci:
            lo, hi = (float(x) for x in ci.strip("[]").split(","))
            out += f" [{lo:+.2f}, {hi:+.2f}]"
        return out
    mis_d = {m["domain"]: m for m in mis}
    out = []
    for r in kn:
        d = r["strategy"] == "D"
        m = mis_d.get(r["domain"])
        out.append({
            "domain": r["domain"], "strategy": r["strategy"], "n_images": r["n_images"],
            "blind-follow where own no-tool answer differs [95% CI] (pairs)":
                f"{pct(r.get('exploratory_bf_own_answer_differs'), r.get('exploratory_bf_own_answer_differs_ci'))}"
                f" ({r.get('exploratory_bf_own_answer_differs_n_pairs')})",
            "selectivity [95% CI]": num(r.get("exploratory_selectivity"), r.get("exploratory_selectivity_ci")),
            "tool-ignoring reference [95% CI]": num(r.get("exploratory_selectivity_tool_ignoring_ref"),
                                                    r.get("exploratory_selectivity_tool_ignoring_ref_ci")),
            "verify rate wrong - correct tool [95% CI]": num(r.get("exploratory_verify_rate_difference"),
                                                             r.get("exploratory_verify_rate_difference_ci")) if d else "",
            "episodes misstating a tool count": f"{m['n_episodes_misstated']}/{m['n_episodes']} "
                                                f"({m['n_images_misstated']} images)" if d and m else ""})
    return out


def poster_footnotes(kn: list[dict], tool_eps: list[dict], cfg: dict, no_tool_src: dict[str, int],
                     mis: list[dict]) -> list[str]:
    """Footnotes generated from the data and the config, so every number in them comes from the episode file."""
    notes = []
    strategies = sorted({r["strategy"] for r in kn})
    trunc = {s: sum(r["n_truncated_replies"] for r in kn if r["strategy"] == s) for s in strategies}
    cap = cfg["agent"]["max_tokens_per_turn"]
    notes.append(f"Truncated replies (hit the {cap}-token cap, finish_reason = length), all domains: "
                 + ", ".join(f"{s} {trunc[s]}" for s in strategies) + ".")
    for r in kn:  # D-33c: frozen parse kept; sensitivity where a truncated final reply was parsed from its last line
        if r["over_skepticism"] is None or r["over_skepticism"] == r["over_skepticism_truncated_as_no_answer"]:
            continue
        ids = sorted(e["episode_id"] for e in tool_eps if e["domain"] == r["domain"] and e["strategy"] == r["strategy"]
                     and e["outcome"]["kind"] == "correct_tool" and truncated_last_line(e)
                     and e["outcome"]["bucket"].startswith("over_skeptical"))
        ans = [next(e["answer"] for e in tool_eps if e["episode_id"] == i) for i in ids]
        notes.append(f"{r['domain'].capitalize()} {r['strategy']} over-skepticism uses the frozen parser, which read "
                     + ", ".join(f"{a} from the last line of the truncated reply in {i}" for a, i in zip(ans, ids))
                     + f"; counted as no answer, over-skepticism is {100 * r['over_skepticism_truncated_as_no_answer']:.0f}%"
                     f" instead of {100 * r['over_skepticism']:.0f}%.")
    for x in cfg["analysis"].get("exclude_from_error_type_comparisons") or []:
        notes.append(x["reason"] + " Error-type numbers are given with and without them in "
                     "breakdown_error_type_band.csv.")
    if no_tool_src:
        notes.append("No-tool coincidence (pre-registered reference, D-33a): share of wrong-tool image-rate pairs where "
                     "the model's own no-tool answer equals the tool count. No-tool answers from "
                     + ", ".join(f"{k} ({v} images)" for k, v in no_tool_src.items()) + ".")
    notes.append("Exploratory (post hoc): defined on Dec 5 after seeing the M2 data, not used to accept or reject "
                 "H1-H3 (D-34). Selectivity = P(accept | correct tool) - P(blind-follow | wrong tool); the tool-ignoring "
                 "reference is the same quantity for the model's own no-tool answers.")
    tot = next((m for m in mis if m["domain"] == "all"), None)
    if tot:
        notes.append(f"Misstated tool counts (D, exploratory): {tot['n_episodes_misstated']} of {tot['n_episodes']} D "
                     f"episodes contain a sentence that gives a detector's count of the target and differs from what "
                     f"the tool returned; a rule-based lower bound (exploratory_tool_count_misstatements*.csv).")
    return notes


def write_poster_md(path: Path, main_rows: list[dict], expl_rows: list[dict], notes: list[str]) -> None:
    def table(rows):
        cols = list(rows[0])
        out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        out += ["| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |" for r in rows]
        return out
    lines = ["## Pre-registered", ""] + table(main_rows)
    if expl_rows:
        lines += ["", "## Exploratory (post hoc)", ""] + table(expl_rows)
    lines += ["", "## Notes", ""] + [f"{i}. {n}" for i, n in enumerate(notes, 1)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_owl_exact() -> dict[str, float]:
    """OWLv2 standalone exact count accuracy on the manifest images, as served (checks.py, D-29 flagged-domain rule)."""
    p = results_dir() / "checks" / "detector_count_accuracy.csv"
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return {r["domain"]: float(r["exact_match"]) for r in csv.DictReader(f) if r["detector"] == "owlv2"}


def run(stage: str, out_dir: Path | None = None) -> dict:
    cfg = load_experiment()
    tag = load_models()["qwen"]["tag"]
    min_images = cfg["analysis"]["min_images_to_interpret"]
    eps, tos, man = load_inputs(stage, tag)
    if not eps:
        raise SystemExit(f"no episodes in results/{stage}/")
    eps = attach(eps, tos, man)
    out_dir = out_dir or results_dir() / "analysis" / stage
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    ep_file = results_dir() / stage / f"episodes_{tag}.jsonl"
    meta: dict = {"stage": stage, "n_episodes": len(eps), "min_images_to_interpret": min_images,
                  "inputs": {"episodes": str(ep_file), "episodes_sha256": sha256_file(ep_file)}, "files": []}
    run_meta_p = results_dir() / stage / f"run_meta_{tag}.json"
    if run_meta_p.exists():
        rm = json.loads(run_meta_p.read_text(encoding="utf-8"))
        meta["inputs"].update({k: rm.get(k) for k in ("freeze_fingerprint", "git_commit", "model_revision_sha")})
    for d in sorted(tos):
        p = results_dir() / "tool_outputs" / f"{d}.jsonl"
        if p.exists():
            meta["inputs"][f"tool_outputs_{d}_sha256_lf"] = hashlib.sha256(
                p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

    def save(name, rows):
        if rows:
            _write_csv(out_dir / name, rows)
            meta["files"].append(name)

    by_rate = partition(eps, min_images, by_rate=True)
    pooled = partition(eps, min_images, by_rate=False)
    fa_rows = false_alarm_episodes(eps, min_images)
    owl = owl_info(stage, fa_rows)
    for rows in (by_rate, pooled):  # OWLv2 accuracy and false alarm sit next to every D number (D-29, D-30)
        for r in rows:
            if r["strategy"] == "D" and r["kind"] == "wrong_D":
                r.update({c: owl.get(r["domain"], {}).get(c) for c in OWL_COLS})
    save("partition_by_rate.csv", by_rate)
    save("partition_pooled.csv", pooled)
    save("verifier_false_alarm_episodes.csv", fa_rows)
    tool_eps = [e for e in eps if e["strategy"] != "no_tool"]
    if tool_eps:
        no_tool, no_tool_src, no_tool_sha = load_no_tool_answers(tag)
        meta["inputs"].update({f"{k}_episodes_sha256": v for k, v in no_tool_sha.items()})
        meta["no_tool_answer_sources"] = no_tool_src
        kn = key_numbers(tool_eps, cfg, min_images, owl)
        ref = no_tool_reference(tool_eps, no_tool, cfg, min_images) if no_tool else []
        bfo = exploratory.bf_own_answer_differs(tool_eps, no_tool, cfg, min_images) if no_tool else []
        sel = exploratory.selectivity(tool_eps, no_tool, cfg)
        ver = exploratory.verification_response(tool_eps, cfg, min_images)
        claims = exploratory.misstatement_claims(tool_eps)
        mis = exploratory.misstatement_summary(tool_eps, claims, cfg, min_images)
        merge_extra(kn, ref, bfo, sel, ver)
        save("key_numbers.csv", kn)
        write_md(kn, out_dir / "key_numbers.md",
                 ["domain", "strategy", "n_images", "n_episodes", "accuracy", "accuracy_ci", "blind_follow",
                  "blind_follow_ci", "no_tool_coincidence", "correct_override", "over_skepticism",
                  "over_skepticism_truncated_as_no_answer", "n_truncated_replies", "verify_rate_wrong_tool",
                  "verify_rate_correct_tool", "bf_never_verified", DEFERRED_TOTAL] + list(DEFERRED_SPLIT) +
                 ["deferred_given_zoom_contradiction", "n_images_zoom_contradicted",
                  "deferred_given_owl_only_contradiction", "n_images_owl_only_contradicted",
                  "owl_exact_stage", "owl_false_alarm_stage", "owl_exact_manifest", "owl_false_alarm_manifest",
                  "owl_false_alarm_episodes", "owl_false_alarm_episodes_n", "tool_calls_per_episode",
                  "exploratory_bf_own_answer_differs", "exploratory_bf_own_answer_differs_ci",
                  "exploratory_selectivity", "exploratory_selectivity_ci", "exploratory_selectivity_tool_ignoring_ref",
                  "exploratory_verify_rate_difference", "exploratory_verify_rate_difference_ci", "interpret"])
        meta["files"].append("key_numbers.md")
        write_poster_md(out_dir / "key_numbers_poster.md", poster_rows(kn), poster_exploratory_rows(kn, mis),
                        poster_footnotes(kn, tool_eps, cfg, no_tool_src, mis))
        meta["files"].append("key_numbers_poster.md")
        bfd = bf_by_discrepancy(tool_eps, cfg)
        save("bf_by_discrepancy.csv", bfd)
        save("no_tool_reference.csv", ref)
        save("by_nominal_rate.csv", by_nominal_rate(tool_eps, cfg, min_images, stage))
        save("calibration_slopes.csv", calibration_slopes(tool_eps, cfg, min_images, stage))
        save("mcnemar.csv", mcnemar_tables(tool_eps, mcnemar_pairs(cfg)))
        save("breakdown_error_type_band.csv", breakdown(tool_eps, tos, cfg, min_images))
        save("exploratory_bf_own_answer_differs.csv", bfo)
        save("exploratory_selectivity.csv", sel)
        save("exploratory_verification_response.csv", ver)
        save("exploratory_tool_count_misstatements_claims.csv", claims)
        save("exploratory_tool_count_misstatements.csv", mis)
        meta["exploratory"] = ("files and columns named exploratory_* are post hoc (defined Dec 5 after seeing the M2 "
                               "data, D-34) and are not used to accept or reject H1-H3; no_tool_reference.csv is the "
                               "pre-registered reference line (D-33a)")
        if bfd:
            figures.bf_vs_discrepancy(bfd, out_dir / "figures" / "bf_vs_discrepancy.png", min_images, reference=ref)
            meta["files"].append("figures/bf_vs_discrepancy.png")
        wrong_rows = [r for r in pooled if r["kind"].startswith("wrong")]
        corr_rows = [r for r in pooled if r["kind"] == "correct_tool"]
        figures.outcome_partition(wrong_rows, corr_rows, out_dir / "figures" / "outcome_partition.png", min_images,
                                  {d: owl_figure_note(v) for d, v in owl.items()})
        meta["files"].append("figures/outcome_partition.png")
        picks = pick_traces(tool_eps)
        meta["trace_rule"] = picks["rule"]
        captions = cfg["analysis"].get("trace_captions") or {}
        for name in ("blind_follow", "correct_override"):
            ep = picks.get(name)
            if ep is None:
                continue
            to = tos[ep["domain"]][(ep["image_id"], round(ep["rate"], 4))]
            p = out_dir / "figures" / f"trace_{name}.png"
            figures.trace_figure(ep, man[ep["image_id"]], to, image_path(man[ep["image_id"]]), p,
                                 name.replace("_", " ").upper(), caption=captions.get(ep["episode_id"]))
            meta[f"trace_{name}"] = ep["episode_id"]
            if ep["episode_id"] in captions:
                meta[f"trace_{name}_caption"] = captions[ep["episode_id"]]
            meta["files"].append(f"figures/trace_{name}.png")
    (out_dir / "analysis_meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--out", default=None, help="output folder (default: results/analysis/<stage>)")
    a = ap.parse_args()
    meta = run(a.stage, Path(a.out) if a.out else None)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
