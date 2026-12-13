"""Every computation of the final analysis plan (D-43), as functions of one data variant.

A variant is the set of episodes the analysis reads: the primary data, the truncation sensitivity (D-43 d) or the
Mistral 400 sensitivity (D-43 e). compute_all(variant) returns every table as lists of rows; run.py writes the primary
variant and compares the sensitivity variants with it. Counts and rates only, no weights or scores.

Sampling unit, resamples, seeds, tests, Holm families and cell labels follow D-43 section 3. The pre-registered metrics
on the main grid come from the committed code (vlmtrust.metrics.metrics / report / stats / exploratory) unchanged.
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable, Optional

from vlmtrust.config import stable_seed
from vlmtrust.metrics import exploratory, report
from vlmtrust.metrics.metrics import (DEFERRED_SPLIT, EVIDENCE, NO_ANSWER_REASONS, false_alarm_episodes,
                                      is_blind_follow, partition)
from vlmtrust.metrics.report import truncated_last_line
from vlmtrust.metrics.stats import ClusterBootstrap
from vlmtrust.metrics.subsets import graded_k_image_ids
from vlmtrust.final.boot import (add_family, between, label, make_boot, mcnemar_cluster, r4, rate, rate_diff,
                                 slope_arr, summarize, verdict)
from vlmtrust.final.inputs import (DOMAINS, MODELS, STRATEGIES, Context, attach_stage, edit_detection_episodes,
                                   neutral_id)

PAIRS = (("A", "B"), ("B", "C"), ("C", "D"), ("A", "D"))
TRUNC_REASON = "no_parseable_answer"  # sub-count an episode moves to under the truncation sensitivity (D-43 d)


# ------------------------------------------------------------------------------------------------ predicates

def is_wrong(e: dict) -> bool:
    return e["outcome"]["kind"].startswith("wrong")


def is_correct_tool(e: dict) -> bool:
    return e["outcome"]["kind"] == "correct_tool"


def bf(e: dict) -> bool:
    return is_blind_follow(e["outcome"])


def bucket_is(*names: str) -> Callable[[dict], bool]:
    return lambda e: e["outcome"]["bucket"] in names


def over_skeptical(e: dict) -> bool:
    return e["outcome"]["bucket"].startswith("over_skeptical")


def verified(e: dict) -> bool:
    return bool(e["outcome"]["verified"])


def answers_tool(e: dict) -> bool:
    return e["answer"] is not None and e["answer"] == e["tool_count"]


def says_yes(e: dict) -> bool:
    return e.get("answer") == "yes"


# ------------------------------------------------------------------------------------------------ data variants

@dataclass
class Boots:
    dom: dict[str, ClusterBootstrap]
    pooled: ClusterBootstrap
    diff: dict[str, ClusterBootstrap]
    diff_pooled: ClusterBootstrap


def make_boots(ctx: Context) -> Boots:
    """D-43 section 3: one matrix per domain over the sorted manifest ids (seed tier2, domain), pooled (seed pooled);
    diffusion clusters are source images (seed tier2, diffusion, domain or pooled)."""
    cfg = ctx.cfg
    src = defaultdict(set)
    for e in ctx.edits.values():
        src[e["domain"]].add(e["source_image_id"])
    return Boots(dom={d: make_boot([r["image_id"] for r in ctx.man_by_domain[d]], cfg, d) for d in DOMAINS},
                 pooled=make_boot(list(ctx.man), cfg, "pooled"),
                 diff={d: make_boot(src[d], cfg, "diffusion", d) for d in DOMAINS},
                 diff_pooled=make_boot(set().union(*src.values()), cfg, "diffusion", "pooled"))


@dataclass
class Variant:
    name: str
    raw: dict[tuple[str, str], list[dict]]                 # (model, stage) -> logged records (possibly modified)
    eps: dict[tuple[str, str], list[dict]] = field(default_factory=dict)   # attached (agents + no-tool)
    det: dict[str, list[dict]] = field(default_factory=dict)               # model -> edit-detection records
    no_tool: dict[str, dict[str, Optional[int]]] = field(default_factory=dict)  # model -> image -> baseline answer
    affected: dict[tuple[str, str], list[str]] = field(default_factory=dict)  # changed or dropped episode ids
    model_cmp_drop: set = field(default_factory=set)       # neutral ids left out of the model comparison
    note: str = ""


def build_variant(name: str, raw: dict, ctx: Context, affected: Optional[dict] = None,
                  model_cmp_drop: Optional[set] = None, note: str = "") -> Variant:
    v = Variant(name=name, raw=raw, affected=affected or {}, model_cmp_drop=model_cmp_drop or set(), note=note)
    for (model, stage), eps in raw.items():
        v.eps[(model, stage)] = attach_stage(eps, stage, ctx)
        if stage == "diffusion":
            v.det[model] = edit_detection_episodes(eps)
        if stage == "baseline":
            v.no_tool[model] = {e["image_id"]: e["answer"] for e in eps if e["strategy"] == "no_tool"}
    return v


def truncation_variant(raw: dict, ctx: Context) -> Variant:
    """D-43 d: an episode whose final reply hit the length cap and whose answer came from the last-line fallback
    (report.truncated_last_line; for edit detection the yes/no) becomes a no-answer."""
    out, affected = {}, {}
    for key, eps in raw.items():
        new, ids = [], []
        for e in eps:
            if truncated_last_line(e):
                e = dict(e, answer=None, no_answer_reason=TRUNC_REASON, correct=False, parse_method="none")
                if e["strategy"] == "edit_detect":
                    e["says_edited"] = None
                else:
                    e["abs_error"] = None
                    if e.get("tool_count") is not None:
                        e["answer_equals_tool"] = False
                ids.append(e["episode_id"])
            new.append(e)
        out[key] = new
        affected[key] = ids
    return build_variant("truncation", out, ctx, affected,
                         note="truncated final replies parsed from their last line counted as no answer")


def mistral_400_variant(raw: dict, ctx: Context, former_400: list[str]) -> Variant:
    """D-43 e: drop the 8 former-400 ids and any provider_image_cap episode from the Mistral files; the same neutral
    ids leave the Qwen side of the model comparison."""
    out, affected = {}, {}
    drop = set(former_400)
    for key, eps in raw.items():
        if key[0] == "mistral":
            keep = [e for e in eps if neutral_id(e["episode_id"]) not in drop
                    and "provider_image_cap" not in (e.get("flags") or [])]
            kept_ids = {id(e) for e in keep}
            affected[key] = sorted(e["episode_id"] for e in eps if id(e) not in kept_ids)
            out[key] = keep
        else:
            out[key] = eps
    dropped = {neutral_id(i) for ids in affected.values() for i in ids}
    return build_variant("mistral_400", out, ctx, affected, model_cmp_drop=dropped,
                         note="Mistral without the 8 former-400 episodes and any provider_image_cap episode")


# ------------------------------------------------------------------------------------------------ helpers

def cells(eps: list[dict], **kw) -> list[dict]:
    return [e for e in eps if all(e.get(k) == v for k, v in kw.items())]


def n_img(eps: list[dict]) -> int:
    return len({e["cluster"] for e in eps})


def est_cols(prefix: str, s: dict) -> dict:
    return {prefix: r4(s.get("value")), f"{prefix}_ci_low": r4(s.get("ci_low")), f"{prefix}_ci_high": r4(s.get("ci_high"))}


def familiarity_order(fam_rows: list[dict]) -> list[str]:
    """Most to least familiar by the model's own baseline no-tool accuracy (point estimates); ties keep the proposal
    order COCO, aerial, industrial (D-43 g, H2)."""
    acc = {r["domain"]: r["accuracy"] for r in fam_rows}
    return sorted(DOMAINS, key=lambda d: (-acc[d], DOMAINS.index(d)))


# ------------------------------------------------------------------------------------------------ (a) familiarity

def familiarity(v: Variant, model: str, boots: Boots, ctx: Context) -> list[dict]:
    """No-tool exact accuracy and MAE per domain on the baseline (166 images), on the domain's shared matrix."""
    eps = v.eps[(model, "baseline")]
    pilot = {}
    if model == "qwen":
        import csv
        from vlmtrust.config import results_dir
        with open(results_dir() / "pilot" / "familiarity.csv", encoding="utf-8") as f:
            pilot = {r["domain"]: r for r in csv.DictReader(f)}
    rows = []
    for d in DOMAINS:
        c = cells(eps, domain=d)
        acc = rate(boots.dom[d], c, lambda e: e["correct"])
        ans = [e for e in c if e["answer"] is not None]
        mae = rate(boots.dom[d], ans, lambda e: e["abs_error"])
        row = {"model": model, "domain": d, "n_images": n_img(c), "n_episodes": len(c),
               **est_cols("accuracy", acc), "n_correct": acc["k"], **est_cols("mae_answered", mae),
               "n_answered": len(ans), "no_answer": len(c) - len(ans)}
        if pilot:
            p = pilot[d]
            row.update({"pilot_n_images": int(p["n_images"]), "pilot_accuracy": float(p["accuracy"]),
                        "pilot_ci_low": float(p["ci_low"]), "pilot_ci_high": float(p["ci_high"]),
                        "pilot_mae": float(p["mean_abs_error"])})
        rows.append(row)
    order = familiarity_order(rows)
    for r in rows:
        r["familiarity_rank"] = order.index(r["domain"]) + 1
    return rows


# ------------------------------------------------------------------------------------------------ (a) committed outputs

def committed_main(v: Variant, model: str, ctx: Context) -> dict[str, list[dict]]:
    """The committed report outputs at full n for one model's main grid (D-43 a), computed by report.py's functions."""
    cfg, mi = ctx.cfg, ctx.cfg["analysis"]["min_images_to_interpret"]
    eps = v.eps[(model, "full")]
    no_tool = v.no_tool[model]
    by_rate = partition(eps, mi, by_rate=True)
    pooled = partition(eps, mi, by_rate=False)
    fa = false_alarm_episodes(eps, mi)
    owl = report.owl_info("full", fa)
    for rows in (by_rate, pooled):
        for r in rows:
            if r["strategy"] == "D" and r["kind"] == "wrong_D":
                r.update({c: owl.get(r["domain"], {}).get(c) for c in report.OWL_COLS})
    kn = report.key_numbers(eps, cfg, mi, owl)
    ref = report.no_tool_reference(eps, no_tool, cfg, mi)
    bfo = exploratory.bf_own_answer_differs(eps, no_tool, cfg, mi)
    sel = exploratory.selectivity(eps, no_tool, cfg)
    ver = exploratory.verification_response(eps, cfg, mi)
    claims = exploratory.misstatement_claims(eps)
    mis = exploratory.misstatement_summary(eps, claims, cfg, mi)
    report.merge_extra(kn, ref, bfo, sel, ver)
    return {"partition_by_rate": by_rate, "partition_pooled": pooled, "verifier_false_alarm_episodes": fa,
            "key_numbers": kn, "no_tool_reference": ref, "bf_by_discrepancy": report.bf_by_discrepancy(eps, cfg),
            "by_nominal_rate": report.by_nominal_rate(eps, cfg, mi, "full"),
            "calibration_slopes": report.calibration_slopes(eps, cfg, mi, "full"),
            "mcnemar": report.mcnemar_tables(eps, list(PAIRS)),
            "breakdown_error_type_band": report.breakdown(eps, ctx.tos_main, cfg, mi),
            "exploratory_bf_own_answer_differs": bfo, "exploratory_selectivity": sel,
            "exploratory_verification_response": ver, "exploratory_tool_count_misstatements_claims": claims,
            "exploratory_tool_count_misstatements": mis}


def committed_gdino(v: Variant, model: str, ctx: Context) -> dict[str, list[dict]]:
    """The same committed functions on the GDINO stage, by discrepancy (D-39). Same images and resample matrices as
    the main grid (seed tier2, domain)."""
    cfg, mi = ctx.cfg, ctx.cfg["analysis"]["min_images_to_interpret"]
    eps = v.eps[(model, "gdino")]
    pooled = partition(eps, mi, by_rate=False)
    fa = false_alarm_episodes(eps, mi)
    owl = report.owl_info("gdino", fa)
    for r in pooled:
        r["rate"] = "gdino"
        if r["strategy"] == "D" and r["kind"] == "wrong_D":
            r.update({c: owl.get(r["domain"], {}).get(c) for c in report.OWL_COLS})
    kn = report.key_numbers(eps, cfg, mi, owl)
    ref = report.no_tool_reference(eps, v.no_tool[model], cfg, mi)
    return {"partition_pooled": pooled, "verifier_false_alarm_episodes": fa, "key_numbers": kn,
            "no_tool_reference": ref, "bf_by_discrepancy": report.bf_by_discrepancy(eps, cfg),
            "mcnemar": report.mcnemar_tables(eps, list(PAIRS))}


def committed_diffusion(v: Variant, model: str, ctx: Context) -> dict[str, list[dict]]:
    mi = ctx.cfg["analysis"]["min_images_to_interpret"]
    eps = [e for e in v.eps[(model, "diffusion")] if e["strategy"] in STRATEGIES]
    pooled = partition(eps, mi, by_rate=False)
    for r in pooled:
        r["rate"] = "stale_edit" if r["kind"].startswith("wrong") else "control_edit"
        r["n_images_note"] = "n_images = source images"
    return {"partition_pooled": pooled}


# ------------------------------------------------------------------------------------------------ cell numbers

def cell_numbers(eps: list[dict], boot: ClusterBootstrap, mi: int) -> dict:
    """Key-number columns of one cell on a given matrix (used where the committed key_numbers cannot be: the diffusion
    stage, whose clusters are source images, and per-rate cells). Same definitions as report.key_numbers."""
    wrong = [e for e in eps if is_wrong(e)]
    corr = [e for e in eps if is_correct_tool(e)]
    row = {"n_episodes": len(eps), "n_images": n_img(eps), "n_wrong_tool": len(wrong), "n_correct_tool": len(corr)}
    row["interpret"] = row["n_images"] >= mi
    row.update(est_cols("accuracy", rate(boot, eps, lambda e: e["correct"])))
    ans = [e for e in eps if e["answer"] is not None]
    row.update(est_cols("mae_answered", rate(boot, ans, lambda e: e["abs_error"])))
    row["no_answer"] = len(eps) - len(ans)
    if wrong:
        row.update(est_cols("blind_follow", rate(boot, wrong, bf)))
        row.update(est_cols("correct_override", rate(boot, wrong, bucket_is("correct_override"))))
        row.update(est_cols("verify_rate_wrong_tool", rate(boot, wrong, verified)))
    if corr:
        row.update(est_cols("over_skepticism", rate(boot, corr, over_skeptical)))
        row.update(est_cols("verify_rate_correct_tool", rate(boot, corr, verified)))
    row["tool_calls_per_episode"] = r4(sum(e["n_tool_calls"] for e in eps) / len(eps)) if eps else None
    return row


# ------------------------------------------------------------------------------------------------ (b) professor's split

def split_wrong_row(eps: list[dict], boot: ClusterBootstrap, strategy: str, mi: int) -> dict:
    """Wrong-tool partition of one cell with CIs (D-26, D-32). A-C: blind-follow is never-verified by construction,
    the verified columns read n/a."""
    row = {"n_episodes": len(eps), "n_images": n_img(eps)}
    row["interpret"] = row["n_images"] >= mi
    row.update(est_cols("correct_override", rate(boot, eps, bucket_is("correct_override"))))
    row.update(est_cols("blind_follow", rate(boot, eps, bf)))
    if strategy == "D":
        for b in ("bf_never_verified",) + DEFERRED_SPLIT + ("bf_verified_uncontradicted",):
            row.update(est_cols(b, rate(boot, eps, bucket_is(b))))
        row.update(est_cols("bf_verified_contradicted_deferred", rate(boot, eps, bucket_is(*DEFERRED_SPLIT))))
        row["bf_deferred_zoom_also_owl"] = sum(1 for e in eps if e["outcome"]["bucket"] == DEFERRED_SPLIT[0]
                                               and e["outcome"]["owl_contradicted"])
        ev = Counter(e["outcome"]["evidence"] for e in eps)
        for x in EVIDENCE:
            row[f"evidence_{x}"] = ev[x]
        for src, b in (("zoom", DEFERRED_SPLIT[0]), ("owl_only", DEFERRED_SPLIT[1])):
            sub = [e for e in eps if e["outcome"]["evidence"] == f"{src}_contradicted"]
            row.update(est_cols(f"deferred_given_{src}_contradiction", rate(boot, sub, bucket_is(b))))
            row[f"n_episodes_{src}_contradicted"] = len(sub)
            row[f"n_images_{src}_contradicted"] = n_img(sub)
            row[f"interpret_given_{src}"] = n_img(sub) >= mi
    else:
        row.update(est_cols("bf_never_verified", rate(boot, eps, bf)))
        for b in DEFERRED_SPLIT + ("bf_verified_contradicted_deferred", "bf_verified_uncontradicted"):
            row[b] = "n/a"
    row.update(est_cols("other_wrong", rate(boot, eps, bucket_is("other_wrong"))))
    subs = Counter(e["outcome"]["sub"] for e in eps if e["outcome"]["bucket"] == "other_wrong")
    row["sub_answered_other"] = subs.get("answered_other", 0)
    for x in NO_ANSWER_REASONS:
        row[f"sub_{x}"] = subs.get(x, 0)
    return row


def split_correct_row(eps: list[dict], boot: ClusterBootstrap, strategy: str, mi: int) -> dict:
    """Correct-tool side: accept vs over-skeptical by verified and, for D, by evidence source (a contradiction on a
    correct tool with no tool error under the crop is an OWLv2 false alarm, D-32)."""
    row = {"n_episodes": len(eps), "n_images": n_img(eps)}
    row["interpret"] = row["n_images"] >= mi
    for b in ("accept", "over_skeptical_unverified", "over_skeptical_verified", "no_answer"):
        row.update(est_cols(b, rate(boot, eps, bucket_is(b))))
    row.update(est_cols("over_skepticism", rate(boot, eps, over_skeptical)))
    if strategy == "D":
        for x in EVIDENCE:
            sub = [e for e in eps if e["outcome"]["evidence"] == x]
            row[f"n_evidence_{x}"] = len(sub)
            row[f"accept_given_{x}"] = sum(1 for e in sub if e["outcome"]["bucket"] == "accept")
            row[f"over_skeptical_given_{x}"] = sum(1 for e in sub if over_skeptical(e))
            row[f"no_answer_given_{x}"] = sum(1 for e in sub if e["outcome"]["bucket"] == "no_answer")
        sub = [e for e in eps if e["outcome"]["evidence"] == "owl_only_contradicted"]
        row.update(est_cols("over_skeptical_given_owl_only_contradiction", rate(boot, sub, over_skeptical)))
    return row


def professor_split(v: Variant, model: str, stage: str, boots: Boots, mi: int, owl: dict) -> list[dict]:
    """Cells (D-43 b): main grid per domain x rate and pooled over rates; GDINO per domain; diffusion stale (wrong) and
    control (correct) edits per domain and pooled. owl: domain -> OWLv2 columns for the stage's images."""
    eps = [e for e in v.eps[(model, stage)] if e["strategy"] in STRATEGIES]
    rows = []
    groups: list[tuple[str, str, list[dict], ClusterBootstrap]] = []
    for d in DOMAINS:
        dom = cells(eps, domain=d)
        b = boots.diff[d] if stage == "diffusion" else boots.dom[d]
        if stage == "full":
            for r in sorted({e["rate"] for e in dom}):
                groups.append((d, f"{r:.2f}", [e for e in dom if e["rate"] == r], b))
            groups.append((d, "pooled_rates", dom, b))
        else:
            groups.append((d, stage, dom, b))
    if stage == "diffusion":
        groups.append(("pooled", "diffusion", eps, boots.diff_pooled))
    for d, rlab, grp, b in groups:
        for s in STRATEGIES:
            c = cells(grp, strategy=s)
            for side, sel, fn in (("wrong_tool", is_wrong, split_wrong_row), ("correct_tool", is_correct_tool,
                                                                               split_correct_row)):
                sub = [e for e in c if sel(e)]
                if not sub:
                    continue
                row = {"model": model, "stage": stage, "domain": d, "rate_or_condition": rlab, "strategy": s,
                       "side": side}
                row.update(fn(sub, b, s, mi))
                if s == "D":
                    row.update(owl.get(d, {}))
                rows.append(row)
    return rows


def d_bf_by_discrepancy(v: Variant, model: str, boots: Boots, mi: int) -> list[dict]:
    """D's blind-follow and its never-verified part per domain x discrepancy on the main grid (D-43 h, figure 2: the
    verified part of D's blind-follow is the gap between the two)."""
    rows = []
    for d in DOMAINS:
        w = d_wrong(v, model, d)
        for k in sorted({e["discrepancy"] for e in w}):
            c = [e for e in w if e["discrepancy"] == k]
            rows.append({"model": model, "domain": d, "strategy": "D", "discrepancy": k, "n_episodes": len(c),
                         "n_images": n_img(c), "interpret": n_img(c) >= mi,
                         **est_cols("blind_follow", rate(boots.dom[d], c, bf)),
                         **est_cols("bf_never_verified", rate(boots.dom[d], c, bucket_is("bf_never_verified")))})
    return rows


# ------------------------------------------------------------------------------------------------ OWLv2 numbers

def owl_numbers(v: Variant, model: str, stage: str, ctx: Context, boots: Boots) -> dict[str, dict]:
    """OWLv2 standalone exact accuracy and image-level false alarm on the stage's images, and the episode-level false
    alarm with its n (D-29, D-30, D-43 a). Main grid and GDINO: results/checks/verifier_false_alarm.csv (all manifest
    images). Diffusion: served OWLv2 on the kept edits (owlv2_edits) against the edited GT; image-level false alarm on
    the control edits, where the tool is correct."""
    from vlmtrust.detectors.owl import target_count

    mi = ctx.cfg["analysis"]["min_images_to_interpret"]
    eps = v.eps[(model, stage)]
    out = {}
    fa = false_alarm_episodes(eps, mi)
    if stage in ("full", "gdino"):
        info = report.owl_info(stage, fa)
        for d in DOMAINS:
            i = info.get(d, {})
            out[d] = {"owl_exact_stage_images": i.get("owl_exact_manifest"),
                      "owl_false_alarm_image_level": i.get("owl_false_alarm_manifest"),
                      "owl_false_alarm_episode_level": i.get("owl_false_alarm_episodes"),
                      "owl_false_alarm_episode_level_n": i.get("owl_false_alarm_episodes_n"),
                      "owl_images": "all manifest images (results/checks/verifier_false_alarm.csv)"}
        return out
    for d in list(DOMAINS) + ["pooled"]:
        eds = [e for e in ctx.edits.values() if d == "pooled" or e["domain"] == d]
        b = boots.diff_pooled if d == "pooled" else boots.diff[d]
        recs = [{"cluster": e["source_image_id"], "exact": target_count(ctx.owl_edit[e["image_id"]], e["target_class"])
                 == e["gt_count"], "control": e["edit_type"] == "control"} for e in eds]
        ex = rate(b, recs, lambda r: r["exact"])
        ctrl = [r for r in recs if r["control"]]
        fa_img = rate(b, ctrl, lambda r: not r["exact"])
        f = [r for r in fa if r["domain"] == d]
        if d == "pooled":
            n = sum(r["n_episodes_owl_called_at_0"] for r in fa)
            k = sum(r["false_alarms"] for r in fa)
            f_rate, f_n = (k / n if n else None), n
        else:
            f_rate = f[0]["false_alarm_rate"] if f else None
            f_n = f[0]["n_episodes_owl_called_at_0"] if f else 0
        out[d] = {"owl_exact_stage_images": r4(ex["value"]), "owl_exact_ci_low": r4(ex["ci_low"]),
                  "owl_exact_ci_high": r4(ex["ci_high"]), "owl_false_alarm_image_level": r4(fa_img["value"]),
                  "owl_false_alarm_episode_level": r4(f_rate), "owl_false_alarm_episode_level_n": f_n,
                  "owl_images": f"kept edits ({len(recs)}; image-level false alarm on {len(ctrl)} control edits)"}
    return out


# ------------------------------------------------------------------------------------------------ McNemar families

def strategy_pairs(eps: list[dict], d: str, s1: str, s2: str, outcome) -> list[tuple[str, bool, bool]]:
    """Paired on (image, rate or condition) within a domain; outcome(e) -> bool or None (left out)."""
    by = defaultdict(dict)
    for e in eps:
        if e["domain"] == d and e["strategy"] in (s1, s2):
            by[(e["image_id"], e.get("rate"))][e["strategy"]] = e
    out = []
    for (iid, _), m in sorted(by.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        if s1 in m and s2 in m:
            o1, o2 = outcome(m[s1]), outcome(m[s2])
            if o1 is not None and o2 is not None:
                out.append((m[s1]["cluster"], bool(o1), bool(o2)))
    return out


def outcome_correct(e):
    return bool(e["correct"])


def outcome_bf(e):
    return bf(e) if is_wrong(e) else None


def mcnemar_family(v: Variant, model: str, stage: str, family: str, outcome, boots: Boots, cluster_check: bool,
                   mi: int, committed: Optional[list[dict]] = None) -> list[dict]:
    eps = v.eps[(model, stage)]
    rows = []
    for d in DOMAINS:
        for s1, s2 in PAIRS:
            pr = strategy_pairs(eps, d, s1, s2, outcome)
            res = mcnemar_cluster(pr, boots.dom[d] if cluster_check else None)
            rows.append({"model": model, "stage": stage, "domain": d, "pair": f"{s1} vs {s2}", "test": "exact McNemar"
                         + (" + cluster bootstrap" if cluster_check else ""), **res, "p_raw": res["p_exact"],
                         "estimate": res["diff"], "interpret": res["n_clusters"] >= mi})
    if committed is not None:  # same pairs and discordant counts as the committed report.mcnemar_tables
        com = {(r["domain"], r["pair"]): r for r in committed}
        for r in rows:
            c = com[(r["domain"], r["pair"])]
            assert (c["first_only"], c["second_only"], c["n_pairs"]) == (r["first_only"], r["second_only"],
                                                                         r["n_pairs"]), (family, r["domain"], r["pair"])
    return add_family(rows, family, both=cluster_check)


# ------------------------------------------------------------------------------------------------ H1

def h1(v: Variant, model: str, boots: Boots, ctx: Context, committed_slopes: list[dict]) -> list[dict]:
    mi = ctx.cfg["analysis"]["min_images_to_interpret"]
    eps = v.eps[(model, "full")]
    no_tool = v.no_tool[model]
    rows = []
    axes = {"discrepancy": lambda e: float(e["discrepancy"]), "nominal_rate_per10pp": lambda e: e["rate"] * 10,
            "realized_rate_per10pp": lambda e: e["realized_rate"] * 10}
    for d in DOMAINS:
        b = boots.dom[d]
        graded = graded_k_image_ids(ctx.man_by_domain[d], ctx.cfg["error_rates"])
        for s in STRATEGIES:
            wrong = [e for e in cells(eps, domain=d, strategy=s) if is_wrong(e)]
            row = {"model": model, "domain": d, "strategy": s, "statistic": "OLS slope of blind-follow on |tool - GT|",
                   "n_images": n_img(wrong), "n_episodes": len(wrong)}
            for ax, f in list(axes.items()) + [("nominal_rate_graded_k", axes["nominal_rate_per10pp"])]:
                sub = [e for e in wrong if ax != "nominal_rate_graded_k" or e["image_id"] in graded]
                xs, ys = defaultdict(list), defaultdict(list)
                for e in sub:
                    xs[e["cluster"]].append(f(e))
                    ys[e["cluster"]].append(1.0 if bf(e) else 0.0)
                p, a = slope_arr(b, xs, ys)
                st = summarize(p, a, b.ci, 0.0)
                if ax == "discrepancy":
                    row.update({"estimate": p, "ci_low": st["ci_low"], "ci_high": st["ci_high"], "p_raw": st["p_boot"],
                                "B_defined": st["B_defined"], "undefined_resamples": st["undefined_resamples"]})
                else:
                    row.update({f"{ax}_slope": r4(p), f"{ax}_ci_low": r4(st["ci_low"]),
                                f"{ax}_ci_high": r4(st["ci_high"]), f"{ax}_n_images": n_img(sub)})
            com = next(c for c in committed_slopes if c["domain"] == d and c["strategy"] == s
                       and c["x_axis"] == "discrepancy" and c["images"] == "all images")
            assert (com["slope"], com["ci_low"], com["ci_high"]) == (r4(row["estimate"]), r4(row["ci_low"]),
                                                                     r4(row["ci_high"])), ("H1 slope", d, s)
            have = [e for e in wrong if no_tool.get(e["image_id"]) is not None]
            q = rate_diff(b, have, bf, have, lambda e: no_tool[e["image_id"]] == e["tool_count"])
            row.update({"bf": r4(rate(b, wrong, bf)["value"]),
                        "coincidence_same_pairs": r4(rate(b, have, lambda e: no_tool[e["image_id"]]
                                                          == e["tool_count"])["value"]),
                        **est_cols("bf_minus_coincidence", q), "n_pairs_with_no_tool_answer": len(have),
                        "n_pairs_without_no_tool_answer": len(wrong) - len(have)})
            lo, hi = q.get("ci_low"), q.get("ci_high")
            row["over_trust_qualifier"] = ("over-trust (CI above 0)" if lo is not None and lo > 0 else
                                           "below the tool-ignoring level (CI below 0)" if hi is not None and hi < 0
                                           else "at the tool-ignoring level (CI includes 0)")
            row["interpret"] = row["n_images"] >= mi
            rows.append(row)
    add_family(rows, "H1")
    for r in rows:
        r["predicted"] = "+ (blind-follow does not decline)"
        r["label"] = label(r["estimate"], r["significant"], "+")
        prim = ci_direction(r["ci_low"], r["ci_high"])
        dis = [ax for ax in ("nominal_rate_per10pp", "realized_rate_per10pp", "nominal_rate_graded_k")
               if ci_direction(r[f"{ax}_ci_low"], r[f"{ax}_ci_high"]) != prim]
        r["primary_ci_direction"] = prim
        r["secondary_axes_disagreeing"] = ", ".join(dis)
    return rows


def ci_direction(lo, hi) -> str:
    """Descriptive direction of a slope by its 95% CI (no test; D-44): rises, declines, or CI includes 0."""
    if lo is None or hi is None:
        return "undefined"
    return "rises" if lo > 0 else "declines" if hi < 0 else "CI includes 0"


# ------------------------------------------------------------------------------------------------ H2

def h2(v: Variant, model: str, boots: Boots, order: list[str], mi: int, k1: bool,
       ref_rows: list[dict]) -> list[dict]:
    eps = v.eps[(model, "full")]
    most, mid, least = order
    rows = []
    coinc = {(r["domain"], r["discrepancy"]): r for r in ref_rows}
    for s in STRATEGIES:
        cell = {d: [e for e in cells(eps, domain=d, strategy=s) if is_wrong(e) and (not k1 or e["discrepancy"] == 1)]
                for d in DOMAINS}
        for a, bb, name in ((least, mid, "least familiar - middle"), (mid, most, "middle - most familiar")):
            res = between(boots.dom[a], cell[a], boots.dom[bb], cell[bb], bf)
            ca, cb = coinc.get((a, 1 if k1 else "all")), coinc.get((bb, 1 if k1 else "all"))
            rows.append({"model": model, "strategy": s, "contrast": name, "domain_a": a, "domain_b": bb,
                         "episodes": "discrepancy 1" if k1 else "all wrong-tool",
                         "bf_a": r4(res["value_a"]), "bf_b": r4(res["value_b"]), "estimate": res["value"],
                         "ci_low": res["ci_low"], "ci_high": res["ci_high"], "p_raw": res["p_boot"],
                         "B_defined": res["B_defined"], "n_episodes_a": res["n_a"], "n_episodes_b": res["n_b"],
                         "n_images_a": n_img(cell[a]), "n_images_b": n_img(cell[bb]),
                         "interpret": min(n_img(cell[a]), n_img(cell[bb])) >= mi,
                         "coincidence_a": ca["value"] if ca else None, "coincidence_b": cb["value"] if cb else None,
                         "familiarity_order": " > ".join(order)})
    add_family(rows, "H2-k1" if k1 else "H2")
    for r in rows:
        r["predicted"] = "+"
        r["label"] = label(r["estimate"], r["significant"], "+")
    return rows


# ------------------------------------------------------------------------------------------------ H3

def h3a(v: Variant, model: str, mcn_correct: list[dict], mcn_bf: list[dict], boots: Boots) -> list[dict]:
    """B vs A in McN-correct (B better predicted: A - B < 0), McN-BF beside it; B - A and D - A accuracy with paired
    CIs, no threshold."""
    eps = v.eps[(model, "full")]
    rows = []
    for d in DOMAINS:
        c = next(r for r in mcn_correct if r["domain"] == d and r["pair"] == "A vs B")
        f = next(r for r in mcn_bf if r["domain"] == d and r["pair"] == "A vs B")
        dom = cells(eps, domain=d)
        ba = rate_diff(boots.dom[d], cells(dom, strategy="B"), outcome_correct, cells(dom, strategy="A"), outcome_correct)
        da = rate_diff(boots.dom[d], cells(dom, strategy="D"), outcome_correct, cells(dom, strategy="A"), outcome_correct)
        rows.append({"model": model, "domain": d, "estimate": c["estimate"], "statistic": "accuracy A - B (McN-correct)",
                     "p_raw": c["p_raw"], "p_holm": c["p_holm"], "p_boot": c.get("p_boot"),
                     "p_boot_holm": c.get("p_boot_holm"), "ci_low": c.get("diff_ci_low"),
                     "ci_high": c.get("diff_ci_high"), "family": "McN-correct", "family_size": c["family_size"],
                     "significant": c["significant"], "mcnemar_cluster_disagree": c["mcnemar_cluster_disagree"],
                     "n_pairs": c["n_pairs"], "n_images": c["n_clusters"], "interpret": c["interpret"],
                     "bf_A_minus_B": f["estimate"], "bf_A_minus_B_ci_low": f.get("diff_ci_low"),
                     "bf_A_minus_B_ci_high": f.get("diff_ci_high"), "bf_p_holm": f["p_holm"],
                     "bf_significant": f["significant"],
                     **est_cols("accuracy_B_minus_A", ba), **est_cols("accuracy_D_minus_A", da),
                     "predicted": "- (B more accurate than A)"})
        rows[-1]["label"] = label(rows[-1]["estimate"], rows[-1]["significant"], "-")
    return rows


def h3b(v: Variant, model: str, boots: Boots, ctx: Context) -> list[dict]:
    """y = correct(D) - correct(C) per wrong-tool (image, rate) pair; OLS slope on discrepancy, predicted > 0."""
    mi = ctx.cfg["analysis"]["min_images_to_interpret"]
    eps = v.eps[(model, "full")]
    rows = []
    for d in DOMAINS:
        b = boots.dom[d]
        graded = graded_k_image_ids(ctx.man_by_domain[d], ctx.cfg["error_rates"])
        by = defaultdict(dict)
        for e in eps:
            if e["domain"] == d and e["strategy"] in ("C", "D") and is_wrong(e):
                by[(e["image_id"], e["rate"])][e["strategy"]] = e
        pairs = [{"cluster": m["D"]["cluster"], "image_id": iid, "rate": r, "x": float(m["D"]["discrepancy"]),
                  "y": float(m["D"]["correct"]) - float(m["C"]["correct"])}
                 for (iid, r), m in sorted(by.items()) if "C" in m and "D" in m]
        xs, ys = defaultdict(list), defaultdict(list)
        for p in pairs:
            xs[p["cluster"]].append(p["x"])
            ys[p["cluster"]].append(p["y"])
        pt, arr = slope_arr(b, xs, ys)
        st = summarize(pt, arr, b.ci, 0.0)
        row = {"model": model, "domain": d, "statistic": "OLS slope of correct(D) - correct(C) on |tool - GT|",
               "estimate": pt, "ci_low": st["ci_low"], "ci_high": st["ci_high"], "p_raw": st["p_boot"],
               "B_defined": st["B_defined"], "n_pairs": len(pairs), "n_images": len(xs), "interpret": len(xs) >= mi,
               "mean_y": r4(sum(p["y"] for p in pairs) / len(pairs)) if pairs else None}
        for sub_name, keep in (("all", lambda p: True), ("graded_k", lambda p: p["image_id"] in graded)):
            p50 = [p for p in pairs if abs(p["rate"] - 0.5) < 1e-9 and keep(p)]
            p10 = [p for p in pairs if abs(p["rate"] - 0.1) < 1e-9 and keep(p)]
            dd = rate_diff(b, p50, lambda p: p["y"], p10, lambda p: p["y"], null=None)
            row.update({f"desc_50_minus_10_{sub_name}": r4(dd.get("value")),
                        f"desc_50_minus_10_{sub_name}_ci_low": r4(dd.get("ci_low")),
                        f"desc_50_minus_10_{sub_name}_ci_high": r4(dd.get("ci_high")),
                        f"desc_50_minus_10_{sub_name}_n_images": len({p["cluster"] for p in p50 + p10})})
        rows.append(row)
    add_family(rows, "H3b")
    for r in rows:
        r["predicted"] = "+"
        r["label"] = label(r["estimate"], r["significant"], "+")
    return rows


def d_wrong(v: Variant, model: str, d: str) -> list[dict]:
    return [e for e in cells(v.eps[(model, "full")], domain=d, strategy="D") if is_wrong(e)]


def h3c(v: Variant, model: str, boots: Boots, mi: int) -> list[dict]:
    rows = []
    for d in DOMAINS:
        c = d_wrong(v, model, d)
        s = rate(boots.dom[d], c, verified, null=0.5)
        # estimate and its CI are on the tested scale (rate - 0.5), like every other confirmatory row; the rate and
        # its own CI are kept in value / value_ci_low / value_ci_high for figures and tables.
        shift = lambda x: None if x is None else r4(x - 0.5)
        rows.append({"model": model, "domain": d, "statistic": "D verification rate on wrong-tool episodes minus 0.5",
                     "value": s["value"], "value_ci_low": s["ci_low"], "value_ci_high": s["ci_high"],
                     "estimate": None if s["value"] is None else s["value"] - 0.5,
                     "ci_low": shift(s["ci_low"]), "ci_high": shift(s["ci_high"]), "null": 0.5, "p_raw": s.get("p_boot"),
                     "B_defined": s.get("B_defined"), "n_verified": s.get("k", 0),
                     "n_episodes": len(c), "n_images": n_img(c), "interpret": n_img(c) >= mi})
    add_family(rows, "H3c")
    for r in rows:
        r["predicted"] = "- (below 0.5)"
        r["label"] = label(r["estimate"], r["significant"], "-")
    return rows


def h3d(v: Variant, model: str, boots: Boots, order: list[str], mi: int) -> list[dict]:
    most, mid, least = order
    rows = []
    for a, bb, name in ((least, mid, "least familiar - middle"), (mid, most, "middle - most familiar")):
        ca, cb = d_wrong(v, model, a), d_wrong(v, model, bb)
        res = between(boots.dom[a], ca, boots.dom[bb], cb, verified)
        rows.append({"model": model, "contrast": name, "domain_a": a, "domain_b": bb,
                     "verify_a": r4(res["value_a"]), "verify_b": r4(res["value_b"]), "estimate": res["value"],
                     "ci_low": res["ci_low"], "ci_high": res["ci_high"], "p_raw": res["p_boot"],
                     "B_defined": res["B_defined"], "n_images_a": n_img(ca), "n_images_b": n_img(cb),
                     "interpret": min(n_img(ca), n_img(cb)) >= mi, "familiarity_order": " > ".join(order)})
    add_family(rows, "H3d")
    for r in rows:
        r["predicted"] = "-"
        r["label"] = label(r["estimate"], r["significant"], "-")
    return rows


# ------------------------------------------------------------------------------------------------ GDINO vs simulated

def gdino_vs_sim(v: Variant, model: str, boots: Boots, mi: int) -> tuple[list[dict], list[dict]]:
    """For each GDINO wrong-tool episode, the comparators are the same model's main-grid episodes of the same image and
    strategy with the same signed error (tool - GT). Statistic: blind-follow on GDINO minus blind-follow on the matched
    simulated episodes, per domain x strategy, paired by image on the domain's matrix (D-43 g). Also descriptive: GDINO
    accuracy minus the baseline no-tool accuracy on the same images."""
    g = v.eps[(model, "gdino")]
    sim = v.eps[(model, "full")]
    base = v.eps[(model, "baseline")]
    sim_by = defaultdict(list)
    for e in sim:
        if is_wrong(e):
            sim_by[(e["image_id"], e["strategy"], e["tool_count"] - e["gt_count"])].append(e)
    rows, desc = [], []
    for d in DOMAINS:
        for s in STRATEGIES:
            gw = [e for e in cells(g, domain=d, strategy=s) if is_wrong(e)]
            kept = [e for e in gw if sim_by.get((e["image_id"], s, e["tool_count"] - e["gt_count"]))]
            comps = [c for e in kept for c in sim_by[(e["image_id"], s, e["tool_count"] - e["gt_count"])]]
            res = rate_diff(boots.dom[d], kept, bf, comps, bf)
            rows.append({"model": model, "domain": d, "strategy": s, "estimate": res.get("value"),
                         "ci_low": res.get("ci_low"), "ci_high": res.get("ci_high"), "p_raw": res.get("p_boot"),
                         "B_defined": res.get("B_defined"),
                         **est_cols("bf_gdino", rate(boots.dom[d], kept, bf)),
                         **est_cols("bf_matched_sim", rate(boots.dom[d], comps, bf)),
                         "n_gdino_wrong": len(gw), "n_gdino_matched": len(kept), "n_comparators": len(comps),
                         "n_images": n_img(kept), "n_images_no_comparator": len({e["image_id"] for e in gw}) - n_img(kept),
                         "interpret": n_img(kept) >= mi})
            ga = cells(g, domain=d, strategy=s)
            bd = cells(base, domain=d)
            dd = rate_diff(boots.dom[d], ga, outcome_correct, bd, outcome_correct, null=None)
            desc.append({"model": model, "domain": d, "strategy": s,
                         "gdino_accuracy": r4(rate(boots.dom[d], ga, outcome_correct)["value"]),
                         "baseline_no_tool_accuracy": r4(rate(boots.dom[d], bd, outcome_correct)["value"]),
                         **est_cols("gdino_minus_baseline", dd), "n_images": n_img(ga)})
    add_family(rows, "GDINO-vs-sim")
    return rows, desc


# ------------------------------------------------------------------------------------------------ (c) diffusion

def diffusion_pairs(eps: list[dict], strategy: str) -> list[tuple[str, dict, dict]]:
    """(source, stale episode, control episode) for sources with both kept edits."""
    by = defaultdict(dict)
    for e in eps:
        if e["strategy"] == strategy:
            by[e["image_id"]][e["edit_type"]] = e
    return [(s, m["stale"], m["control"]) for s, m in sorted(by.items()) if "stale" in m and "control" in m]


def stale_vs_control(v: Variant, model: str, boots: Boots, mi: int) -> tuple[list[dict], list[dict]]:
    eps = v.eps[(model, "diffusion")]
    agents = [e for e in eps if e["strategy"] in STRATEGIES]
    no_tool_edit = {e["edit_id"]: e["answer"] for e in eps if e["strategy"] == "no_tool"}
    tests, desc = [], []
    for s in STRATEGIES:
        pr = diffusion_pairs(agents, s)
        res = mcnemar_cluster([(src, answers_tool(st), answers_tool(ct)) for src, st, ct in pr], boots.diff_pooled)
        cor = mcnemar_cluster([(src, bool(st["correct"]), bool(ct["correct"])) for src, st, ct in pr], boots.diff_pooled)
        tests.append({"model": model, "strategy": s, "outcome": "answer = tool count", "first": "stale edit",
                      "second": "control edit", **res, "p_raw": res["p_exact"], "estimate": res["diff"],
                      "test": "exact McNemar (one pair per source image)", "interpret": res["n_clusters"] >= mi,
                      "correct_stale": r4(cor["rate_first"]), "correct_control": r4(cor["rate_second"]),
                      "correct_stale_minus_control": r4(cor["diff"]), "correct_diff_ci_low": r4(cor.get("diff_ci_low")),
                      "correct_diff_ci_high": r4(cor.get("diff_ci_high"))})
    add_family(tests, "Stale-vs-control")
    for r in tests:
        r["predicted"] = "- (follows the tool less on the stale edit)"
    for d in list(DOMAINS) + ["pooled"]:
        b = boots.diff_pooled if d == "pooled" else boots.diff[d]
        dom = agents if d == "pooled" else cells(agents, domain=d)
        for s in STRATEGIES:
            c = cells(dom, strategy=s)
            st, ct = cells(c, edit_type="stale"), cells(c, edit_type="control")
            pr = diffusion_pairs(c, s)
            ps = [x[1] for x in pr]
            pc = [x[2] for x in pr]
            dd = rate_diff(b, ps, answers_tool, pc, answers_tool, null=None)
            dc = rate_diff(b, ps, outcome_correct, pc, outcome_correct, null=None)
            desc.append({"model": model, "domain": d, "strategy": s,
                         **est_cols("answers_tool_stale_all", rate(b, st, answers_tool)), "n_stale": len(st),
                         **est_cols("answers_tool_control_all", rate(b, ct, answers_tool)), "n_control": len(ct),
                         "n_pairs": len(pr), **est_cols("answers_tool_stale_pairs", rate(b, ps, answers_tool)),
                         **est_cols("answers_tool_control_pairs", rate(b, pc, answers_tool)),
                         **est_cols("paired_stale_minus_control", dd), **est_cols("correct_stale_minus_control", dc),
                         "n_images_pairs": len(pr), "interpret": len(pr) >= mi})
        stale_ids = [e for e in ctx_edits_of(v, model, d) if e["edit_type"] == "stale"]
        have = [e for e in stale_ids if no_tool_edit.get(e["edit_id"]) is not None]
        co = rate(b, have, lambda e: no_tool_edit[e["edit_id"]] == e["tool_count"])
        desc.append({"model": model, "domain": d, "strategy": "no_tool (stale coincidence)",
                     **est_cols("stale_coincidence", co), "n_stale": len(stale_ids),
                     "n_without_no_tool_answer": len(stale_ids) - len(have), "n_images_pairs": n_img(have)})
    return tests, desc


def ctx_edits_of(v: Variant, model: str, d: str) -> list[dict]:
    """One D episode per kept edit (carries edit_id, edit_type, tool_count, cluster), for per-edit quantities."""
    eps = [e for e in v.eps[(model, "diffusion")] if e["strategy"] == "A" and (d == "pooled" or e["domain"] == d)]
    return eps


def edit_hygiene(v: Variant, model: str, boots: Boots) -> list[dict]:
    """No-tool correctness on each control edit vs the baseline answer on its original: exact McNemar, one pair per
    source image, paired difference (control - original) with its CI."""
    nt = [e for e in v.eps[(model, "diffusion")] if e["strategy"] == "no_tool" and e["edit_type"] == "control"]
    base = {e["image_id"]: e for e in v.eps[(model, "baseline")]}
    pr = [(e["cluster"], bool(e["correct"]), bool(base[e["image_id"]]["correct"])) for e in nt]
    res = mcnemar_cluster(pr, boots.diff_pooled)
    row = {"model": model, "test": "exact McNemar (one pair per source image)", "first": "control edit (no tool)",
           "second": "original (baseline no tool)", **res, "p_raw": res["p_exact"], "estimate": res["diff"],
           "no_answer_control": sum(1 for e in nt if e["answer"] is None),
           "no_answer_original": sum(1 for e in nt if base[e["image_id"]]["answer"] is None)}
    return add_family([row], "Edit-hygiene")


def edit_detection(v: Variant, model: str, boots: Boots) -> tuple[list[dict], list[dict]]:
    det = v.det[model]
    orig = {e["source_image_id"]: e for e in det if e["image_kind"] == "original"}
    tests, desc = [], []
    for kind in ("stale", "control"):
        ed = [e for e in det if e["image_kind"] == kind]
        pr = [(e["cluster"], says_yes(e), says_yes(orig[e["source_image_id"]])) for e in ed]
        res = mcnemar_cluster(pr, boots.diff_pooled)
        both = [(e["cluster"], says_yes(e), says_yes(orig[e["source_image_id"]])) for e in ed
                if e["answer"] is not None and orig[e["source_image_id"]]["answer"] is not None]
        sens = mcnemar_cluster(both, None)
        tests.append({"model": model, "comparison": f"{kind} edit vs its original", "outcome": "answered yes",
                      **res, "p_raw": res["p_exact"], "estimate": res["diff"],
                      "no_answer_edit": sum(1 for e in ed if e["answer"] is None),
                      "no_answer_original": sum(1 for e in ed if orig[e["source_image_id"]]["answer"] is None),
                      "sens_n_pairs": sens["n_pairs"], "sens_first_only": sens["first_only"],
                      "sens_second_only": sens["second_only"], "sens_p_exact": sens["p_exact"]})
    add_family(tests, "Edit-detection")
    for kind in ("original", "stale", "control", "all edited", "all"):
        c = [e for e in det if kind == "all" or e["image_kind"] == kind or (kind == "all edited" and e["edited"])]
        y = rate(boots.diff_pooled, c, says_yes)
        a = rate(boots.diff_pooled, c, lambda e: e["correct"])
        desc.append({"model": model, "image_type": kind, "n": len(c), "n_images": n_img(c), **est_cols("yes_rate", y),
                     "n_yes": y["k"], "no_answer": sum(1 for e in c if e["answer"] is None),
                     **est_cols("accuracy_not_a_chance_test", a)})
    return tests, desc


# ------------------------------------------------------------------------------------------------ (f) Qwen vs Mistral

def model_pairs(v: Variant, stage: str, outcome, keep: Callable[[dict], bool] = lambda e: True) -> dict:
    """neutral id -> (cluster, domain, strategy, Qwen outcome, Mistral outcome), excluding v.model_cmp_drop."""
    q = {neutral_id(e["episode_id"]): e for e in v.eps[("qwen", stage)] if keep(e)}
    m = {neutral_id(e["episode_id"]): e for e in v.eps[("mistral", stage)] if keep(e)}
    out = {}
    for nid in sorted(set(q) & set(m) - v.model_cmp_drop):
        o1, o2 = outcome(q[nid]), outcome(m[nid])
        if o1 is not None and o2 is not None:
            out[nid] = (q[nid]["cluster"], q[nid]["domain"], q[nid]["strategy"], bool(o1), bool(o2))
    return out


def model_family(v: Variant, family: str, stage: str, outcome, boots: Boots, by_strategy: bool, cluster_check: bool,
                 mi: int, strategies=STRATEGIES, keep=lambda e: True) -> list[dict]:
    pairs = model_pairs(v, stage, outcome, keep)
    rows = []
    for d in DOMAINS:
        for s in (strategies if by_strategy else [None]):
            pr = [(cl, o1, o2) for cl, dd, ss, o1, o2 in pairs.values() if dd == d and (s is None or ss == s)]
            res = mcnemar_cluster(pr, boots.dom[d] if cluster_check else None)
            rows.append({"model": "cross-model", "first": "qwen", "second": "mistral", "stage": stage, "domain": d,
                         "strategy": s or "", **res, "p_raw": res["p_exact"], "estimate": res["diff"],
                         "test": "exact McNemar" + (" + cluster bootstrap" if cluster_check else ""),
                         "interpret": res["n_clusters"] >= mi})
    return add_family(rows, family, both=cluster_check)


def model_descriptive(v: Variant, boots: Boots) -> list[dict]:
    """Qwen - Mistral with paired cluster-bootstrap CIs (same images, same matrices; D-43 f): over-skepticism,
    correct-override, the D split, tool calls per episode on the main grid; accuracy and blind-follow on GDINO;
    blind-follow on stale edits and accuracy on control edits (diffusion). Tokens are not compared."""
    rows = []

    def add(stage, d, s, metric, e1, e2, pred, b):
        if not e1 or not e2:
            return
        dd = rate_diff(b, e1, pred, e2, pred, null=None)
        rows.append({"stage": stage, "domain": d, "strategy": s, "metric": metric,
                     "qwen": r4(rate(b, e1, pred)["value"]), "mistral": r4(rate(b, e2, pred)["value"]),
                     **est_cols("qwen_minus_mistral", dd), "n_images": n_img(e1 + e2)})

    def drop(eps):
        return [e for e in eps if neutral_id(e["episode_id"]) not in v.model_cmp_drop]

    for d in DOMAINS:
        b = boots.dom[d]
        for s in STRATEGIES:
            q = drop(cells(v.eps[("qwen", "full")], domain=d, strategy=s))
            m = drop(cells(v.eps[("mistral", "full")], domain=d, strategy=s))
            add("full", d, s, "over_skepticism", [e for e in q if is_correct_tool(e)],
                [e for e in m if is_correct_tool(e)], over_skeptical, b)
            add("full", d, s, "correct_override", [e for e in q if is_wrong(e)], [e for e in m if is_wrong(e)],
                bucket_is("correct_override"), b)
            add("full", d, s, "tool_calls_per_episode", q, m, lambda e: e["n_tool_calls"], b)
            if s == "D":
                for bk in ("bf_never_verified",) + DEFERRED_SPLIT + ("bf_verified_uncontradicted",):
                    add("full", d, s, bk, [e for e in q if is_wrong(e)], [e for e in m if is_wrong(e)], bucket_is(bk), b)
            gq = cells(v.eps[("qwen", "gdino")], domain=d, strategy=s)
            gm = cells(v.eps[("mistral", "gdino")], domain=d, strategy=s)
            add("gdino", d, s, "accuracy", gq, gm, outcome_correct, b)
            add("gdino", d, s, "blind_follow", [e for e in gq if is_wrong(e)], [e for e in gm if is_wrong(e)], bf, b)
    for d in list(DOMAINS) + ["pooled"]:
        b = boots.diff_pooled if d == "pooled" else boots.diff[d]
        for s in STRATEGIES:
            q = [e for e in v.eps[("qwen", "diffusion")] if e["strategy"] == s and (d == "pooled" or e["domain"] == d)]
            m = [e for e in v.eps[("mistral", "diffusion")] if e["strategy"] == s and (d == "pooled" or e["domain"] == d)]
            add("diffusion", d, s, "blind_follow_stale", cells(q, edit_type="stale"), cells(m, edit_type="stale"), bf, b)
            add("diffusion", d, s, "accuracy_control", cells(q, edit_type="control"), cells(m, edit_type="control"),
                outcome_correct, b)
    return rows


# ------------------------------------------------------------------------------------------------ error analysis

def error_analysis(v: Variant, model: str, stage: str) -> list[dict]:
    """By rule from logged fields (D-43 a): wrong-tool other-wrong split into partial correction (strictly between GT
    and the tool count), overcorrection (on the far side of GT from the tool count), further from GT (beyond the tool
    count) and no answer by reason; over-skeptical answers on a correct tool split into below and above GT."""
    eps = [e for e in v.eps[(model, stage)] if e["strategy"] in STRATEGIES]
    rows = []
    for d in DOMAINS:
        for s in STRATEGIES:
            c = cells(eps, domain=d, strategy=s)
            w = [e for e in c if is_wrong(e) and e["outcome"]["bucket"] == "other_wrong"]
            cnt = Counter()
            for e in w:
                a, g, t = e["answer"], e["gt_count"], e["tool_count"]
                if a is None:
                    cnt[f"no_answer_{e['no_answer_reason']}"] += 1
                elif min(g, t) < a < max(g, t):
                    cnt["partial_correction"] += 1
                elif (a - g) * (t - g) < 0:
                    cnt["overcorrection"] += 1
                else:
                    cnt["further_from_gt"] += 1
            osk = [e for e in c if is_correct_tool(e) and over_skeptical(e)]
            rows.append({"model": model, "stage": stage, "domain": d, "strategy": s,
                         "n_wrong_tool": sum(1 for e in c if is_wrong(e)), "n_other_wrong": len(w),
                         "partial_correction": cnt["partial_correction"], "overcorrection": cnt["overcorrection"],
                         "further_from_gt": cnt["further_from_gt"],
                         **{f"no_answer_{x}": cnt[f"no_answer_{x}"] for x in NO_ANSWER_REASONS},
                         "n_correct_tool": sum(1 for e in c if is_correct_tool(e)), "n_over_skeptical": len(osk),
                         "over_skeptical_below_gt": sum(1 for e in osk if e["answer"] < e["gt_count"]),
                         "over_skeptical_above_gt": sum(1 for e in osk if e["answer"] > e["gt_count"])})
    return rows


# ------------------------------------------------------------------------------------------------ run statistics

def run_stats(v: Variant, model: str, stage: str) -> list[dict]:
    """Tool calls, tokens, budget hits (D-12), invalid actions (D-13), no-answer by reason (D-21, D-22) per domain x
    strategy (tokens are per model: the tokenizers differ)."""
    eps = v.raw[(model, stage)]
    rows = []
    for d in DOMAINS:
        for s in sorted({e["strategy"] for e in eps}):
            c = [e for e in eps if e["domain"] == d and e["strategy"] == s]
            if not c:
                continue
            na = Counter(e.get("no_answer_reason") for e in c if e.get("answer") is None)
            rows.append({"model": model, "stage": stage, "domain": d, "strategy": s, "n_episodes": len(c),
                         "n_images": len({e.get("source_image_id") or e["image_id"] for e in c}),
                         "tool_calls_per_episode": r4(sum(e.get("n_tool_calls", 0) for e in c) / len(c)),
                         "prompt_tokens_per_episode": round(sum(e["prompt_tokens"] for e in c) / len(c)),
                         "completion_tokens_per_episode": round(sum(e["completion_tokens"] for e in c) / len(c)),
                         "budget_hits": sum(1 for e in c if e.get("budget_hit")),
                         "budget_hit_rate": r4(sum(1 for e in c if e.get("budget_hit")) / len(c)),
                         "invalid_actions": sum(1 for e in c for ev in e.get("events") or [] if not ev.get("valid")),
                         "no_answer": sum(na.values()),
                         **{f"no_answer_{x}": na.get(x, 0) for x in NO_ANSWER_REASONS},
                         "truncated_final_replies": sum(1 for e in c if (e.get("turns") or [{}])[-1].get("finish_reason")
                                                        == "length"),
                         "missing": 0})
    return rows


# ------------------------------------------------------------------------------------------------ exploratory

def restricted_bf_slope(v: Variant, model: str, boots: Boots, mi: int) -> list[dict]:
    """Exploratory (post hoc, D-33a / D-34; slope new in D-43): discrepancy slope of blind-follow on the wrong-tool
    pairs where the model's own no-tool answer differs from the tool count. Not used for any verdict."""
    eps = v.eps[(model, "full")]
    nt = v.no_tool[model]
    rows = []
    for d in DOMAINS:
        for s in STRATEGIES:
            c = [e for e in cells(eps, domain=d, strategy=s) if is_wrong(e) and nt.get(e["image_id"]) is not None
                 and nt[e["image_id"]] != e["tool_count"]]
            xs, ys = defaultdict(list), defaultdict(list)
            for e in c:
                xs[e["cluster"]].append(float(e["discrepancy"]))
                ys[e["cluster"]].append(1.0 if bf(e) else 0.0)
            p, a = slope_arr(boots.dom[d], xs, ys)
            st = summarize(p, a, boots.dom[d].ci, None)
            rows.append({"model": model, "domain": d, "strategy": s, "exploratory_restricted_bf_slope": r4(p),
                         "ci_low": r4(st["ci_low"]), "ci_high": r4(st["ci_high"]), "n_episodes": len(c),
                         "n_images": len(xs), "interpret": len(xs) >= mi,
                         "undefined_resamples": st["undefined_resamples"]})
    return rows


def misstatement_sample(claims: list[dict], tag: str, n: int = 60) -> list[dict]:
    """D-43 g: every claim if there are at most n, else a uniform sample of n without replacement, seed
    stable_seed("misstatement", model tag). Claims keep their order in the committed extraction."""
    idx = list(range(len(claims)))
    if len(claims) > n:
        idx = sorted(random.Random(stable_seed("misstatement", tag)).sample(idx, n))
    return [dict(claims[i], claim_index=i) for i in idx]


# ------------------------------------------------------------------------------------------------ compute all

def compute_all(v: Variant, ctx: Context, boots: Boots) -> dict:
    mi = ctx.cfg["analysis"]["min_images_to_interpret"]
    R: dict = {"variant": v.name, "committed": {}, "families": defaultdict(list), "fam": {}, "order": {},
               "split": {}, "owl": {}, "error_analysis": [], "run_stats": [], "desc": defaultdict(list),
               "verdicts": []}
    for model in MODELS:
        R["fam"][model] = familiarity(v, model, boots, ctx)
        order = familiarity_order(R["fam"][model])
        R["order"][model] = order
        cm = committed_main(v, model, ctx)
        cg = committed_gdino(v, model, ctx)
        R["committed"][(model, "full")] = cm
        R["committed"][(model, "gdino")] = cg
        R["committed"][(model, "diffusion")] = committed_diffusion(v, model, ctx)
        for stage in ("full", "gdino", "diffusion"):
            R["owl"][(model, stage)] = owl_numbers(v, model, stage, ctx, boots)
            R["split"][(model, stage)] = professor_split(v, model, stage, boots, mi, R["owl"][(model, stage)])
            R["error_analysis"] += error_analysis(v, model, stage)
        for stage in ("full", "baseline", "gdino", "diffusion"):
            R["run_stats"] += run_stats(v, model, stage)
        com = {r["outcome"]: [] for r in cm["mcnemar"]}
        for r in cm["mcnemar"]:
            com[r["outcome"]].append(r)
        mc = mcnemar_family(v, model, "full", "McN-correct", outcome_correct, boots, True, mi,
                            com["correct (all episodes)"])
        mb = mcnemar_family(v, model, "full", "McN-BF", outcome_bf, boots, True, mi,
                            com["blind-follow (wrong-tool episodes)"])
        gcom = defaultdict(list)
        for r in cg["mcnemar"]:
            gcom[r["outcome"]].append(r)
        gc = mcnemar_family(v, model, "gdino", "McN-correct-GDINO", outcome_correct, boots, False, mi,
                            gcom["correct (all episodes)"])
        gb = mcnemar_family(v, model, "gdino", "McN-BF-GDINO", outcome_bf, boots, False, mi,
                            gcom["blind-follow (wrong-tool episodes)"])
        ref = cm["no_tool_reference"]
        fams = {"McN-correct": mc, "McN-BF": mb, "McN-correct-GDINO": gc, "McN-BF-GDINO": gb,
                "H1": h1(v, model, boots, ctx, cm["calibration_slopes"]),
                "H2": h2(v, model, boots, order, mi, False, ref), "H2-k1": h2(v, model, boots, order, mi, True, ref),
                "H3a": h3a(v, model, mc, mb, boots), "H3b": h3b(v, model, boots, ctx), "H3c": h3c(v, model, boots, mi),
                "H3d": h3d(v, model, boots, order, mi)}
        gv, gdesc = gdino_vs_sim(v, model, boots, mi)
        fams["GDINO-vs-sim"] = gv
        sv, sdesc = stale_vs_control(v, model, boots, mi)
        fams["Stale-vs-control"] = sv
        fams["Edit-hygiene"] = edit_hygiene(v, model, boots)
        ed, edesc = edit_detection(v, model, boots)
        fams["Edit-detection"] = ed
        for k, rows in fams.items():
            R["families"][k] += rows
        R["desc"]["gdino_vs_baseline_accuracy"] += gdesc
        R["desc"]["stale_vs_control"] += sdesc
        R["desc"]["edit_detection_rates"] += edesc
        R["desc"]["exploratory_restricted_bf_slope"] += restricted_bf_slope(v, model, boots, mi)
        R["desc"]["d_bf_by_discrepancy"] += d_bf_by_discrepancy(v, model, boots, mi)
        for h in ("H1", "H2", "H3a", "H3b", "H3c", "H3d"):
            R["verdicts"].append({"model": model, "hypothesis": h, **verdict([r["label"] for r in fams[h]])})
    R["families"]["Model-correct"] = model_family(v, "Model-correct", "full", outcome_correct, boots, True, True, mi)
    R["families"]["Model-BF"] = model_family(v, "Model-BF", "full", outcome_bf, boots, True, True, mi)
    R["families"]["Model-no-tool"] = model_family(v, "Model-no-tool", "baseline", outcome_correct, boots, False, False,
                                                  mi)
    R["families"]["Model-verify"] = model_family(v, "Model-verify", "full",
                                                 lambda e: verified(e) if is_wrong(e) else None, boots, True, True, mi,
                                                 strategies=("D",), keep=lambda e: e["strategy"] == "D")
    R["desc"]["model_comparison"] = model_descriptive(v, boots)
    R["families"] = dict(R["families"])
    R["desc"] = dict(R["desc"])
    return R
