"""Writers for the final analysis (D-43 h): CSVs under results/final/, the sensitivity comparisons, and the tables
(CSV + LaTeX). Every number written here comes from compute_all(); nothing is typed by hand."""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Optional

from vlmtrust.metrics.summaries import _write_csv
from vlmtrust.final.boot import fmt_p, r4
from vlmtrust.final.inputs import DOMAINS, MODEL_NAME, MODELS, STRATEGIES, neutral_id

CONFIRMATORY = ("H1", "H2", "H3a", "H3b", "H3c", "H3d")
FAMILY_ORDER = ("McN-correct", "McN-BF", "McN-correct-GDINO", "McN-BF-GDINO", "H1", "H2", "H2-k1", "H3b", "H3c", "H3d",
                "GDINO-vs-sim", "Stale-vs-control", "Edit-hygiene", "Edit-detection", "Model-correct", "Model-BF",
                "Model-no-tool", "Model-verify")
P_COLS = {"p_raw", "p_holm", "p_boot", "p_boot_holm", "p_exact", "sens_p_exact"}
EST_COLS = {"estimate", "ci_low", "ci_high", "diff", "diff_ci_low", "diff_ci_high", "rate_first", "rate_second",
            "value", "bf_A_minus_B", "bf_A_minus_B_ci_low", "bf_A_minus_B_ci_high"}
DOMAIN_LABEL = {"coco": "COCO", "aerial": "Aerial", "industrial": "Industrial", "pooled": "Pooled"}
# stages each family reads (for listing the tests whose cells hold an affected episode in the sensitivity files)
FAMILY_STAGES = {"McN-correct": {"full"}, "McN-BF": {"full"}, "McN-correct-GDINO": {"gdino"},
                 "McN-BF-GDINO": {"gdino"}, "H1": {"full", "baseline"}, "H2": {"full"}, "H2-k1": {"full"},
                 "H3a": {"full"}, "H3b": {"full"}, "H3c": {"full"}, "H3d": {"full"}, "GDINO-vs-sim": {"gdino", "full"},
                 "Stale-vs-control": {"diffusion"}, "Edit-hygiene": {"diffusion", "baseline"},
                 "Edit-detection": {"diffusion"}, "Model-correct": {"full"}, "Model-BF": {"full"},
                 "Model-no-tool": {"baseline"}, "Model-verify": {"full"}}
FAMILY_EXTRA_STRATEGIES = {"H1": {"no_tool"}, "H3a": {"A", "B", "D"}, "H3b": {"C", "D"}, "H3c": {"D"}, "H3d": {"D"},
                           "Edit-hygiene": {"no_tool"}, "Edit-detection": {"edit_detect"}, "Model-no-tool": {"no_tool"},
                           "Model-verify": {"D"}}


def clean(row: dict) -> dict:
    out = {}
    for k, v in row.items():
        if k in P_COLS:
            out[k] = fmt_p(v)
        elif isinstance(v, float):
            out[k] = None if math.isnan(v) else round(v, 4)
        else:
            out[k] = v
    return out


def write(path: Path, rows: list[dict]) -> None:
    if rows:
        _write_csv(path, [clean(r) for r in rows])


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------------------------------------ primary outputs

def write_primary(out: Path, R: dict, misstatement: dict) -> list[str]:
    files = []

    def w(rel, rows):
        if rows:
            write(out / rel, rows)
            files.append(rel)

    for (model, stage), tabs in R["committed"].items():
        for name, rows in tabs.items():
            w(f"{model}/{stage}/{name}.csv", rows)
    for model in MODELS:
        w(f"{model}/baseline/familiarity.csv", R["fam"][model])
        for stage in ("full", "gdino", "diffusion"):
            w(f"{model}/{stage}/professor_split.csv", R["split"][(model, stage)])
            w(f"{model}/{stage}/owlv2_numbers.csv", [{"domain": d, **v} for d, v in R["owl"][(model, stage)].items()])
            w(f"{model}/{stage}/error_analysis.csv", [r for r in R["error_analysis"]
                                                      if r["model"] == model and r["stage"] == stage])
        for stage in ("full", "baseline", "gdino", "diffusion"):
            w(f"{model}/{stage}/run_stats.csv", [r for r in R["run_stats"] if r["model"] == model and r["stage"] == stage])
        w(f"{model}/gdino/gdino_vs_baseline_accuracy.csv",
          [r for r in R["desc"]["gdino_vs_baseline_accuracy"] if r["model"] == model])
        w(f"{model}/diffusion/stale_vs_control_descriptive.csv",
          [r for r in R["desc"]["stale_vs_control"] if r["model"] == model])
        w(f"{model}/diffusion/edit_detection_rates.csv",
          [r for r in R["desc"]["edit_detection_rates"] if r["model"] == model])
        w(f"{model}/full/d_split_by_discrepancy.csv",
          [r for r in R["desc"]["d_bf_by_discrepancy"] if r["model"] == model])
        w(f"{model}/full/exploratory_restricted_bf_slope.csv",
          [r for r in R["desc"]["exploratory_restricted_bf_slope"] if r["model"] == model])
        if misstatement.get(model):
            w(f"{model}/full/exploratory_misstatement_precision.csv", [misstatement[model]])
    w("cross_model/model_comparison_descriptive.csv", R["desc"]["model_comparison"])
    for fam in FAMILY_ORDER:
        w(f"tests/{fam}.csv", R["families"][fam])
    w("tests/H3a.csv", R["families"]["H3a"])
    w("tests/verdicts.csv", R["verdicts"])
    return files


# ------------------------------------------------------------------------------------------------ sensitivity

TEST_KEYS = ("model", "stage", "domain", "strategy", "pair", "contrast", "comparison", "first", "second")
TEST_VALS = ("estimate", "ci_low", "ci_high", "p_raw", "p_holm", "significant", "label")


def test_key(fam: str, r: dict) -> tuple:
    return (fam,) + tuple(str(r.get(k, "")) for k in TEST_KEYS)


def compare_tests(R: dict, S: dict, touched: Optional[callable] = None) -> list[dict]:
    """Test rows where the sensitivity changes a value, or whose cell holds an affected episode (touched)."""
    rows = []
    for fam in FAMILY_ORDER + ("H3a",):
        prim = {test_key(fam, r): r for r in R["families"][fam]}
        sens = {test_key(fam, r): r for r in S["families"][fam]}
        for k, p in prim.items():
            s = sens.get(k)
            if s is None:
                continue
            changed = [c for c in TEST_VALS if _neq(p.get(c), s.get(c))]
            if changed or (touched and touched(fam, p)):
                row = {"section": "test", "family": fam, **{c: p.get(c, "") for c in TEST_KEYS}}
                for c in TEST_VALS:
                    row[f"{c}_primary"] = p.get(c)
                    row[f"{c}_sensitivity"] = s.get(c)
                row["changed"] = ", ".join(changed)
                row["decision_changes"] = _neq(p.get("significant"), s.get("significant")) or \
                    _neq(p.get("label"), s.get("label"))
                rows.append(row)
    return rows


def _neq(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return False
        return abs(a - b) > 1e-12
    return a != b


def compare_verdicts(R: dict, S: dict, models=tuple(MODELS)) -> list[dict]:
    sv = {(v["model"], v["hypothesis"]): v for v in S["verdicts"]}
    out = []
    for v in R["verdicts"]:
        if v["model"] not in models:
            continue
        s = sv[(v["model"], v["hypothesis"])]
        counts = lambda x: f"{x['consistent']} consistent / {x['contradicting']} contradicting / {x['inconclusive']} " \
                           f"inconclusive"  # noqa: E731
        out.append({"section": "verdict", "model": v["model"], "hypothesis": v["hypothesis"],
                    "verdict_primary": v["verdict"], "counts_primary": counts(v), "verdict_sensitivity": s["verdict"],
                    "counts_sensitivity": counts(s),
                    "verdict_changes": v["verdict"] != s["verdict"],
                    "counts_change": counts(v) != counts(s)})
    return out


SPLIT_METRICS = ("accuracy", "mae_answered", "blind_follow", "correct_override", "over_skepticism", "accept",
                 "over_skeptical_unverified", "over_skeptical_verified", "no_answer", "bf_never_verified",
                 "bf_verified_contradicted_deferred_zoom", "bf_verified_contradicted_deferred_owl_only",
                 "bf_verified_contradicted_deferred", "bf_verified_uncontradicted", "other_wrong",
                 "verify_rate_wrong_tool", "verify_rate_correct_tool", "deferred_given_zoom_contradiction",
                 "deferred_given_owl_only_contradiction")


def _cell_rows(section: str, key: dict, p: dict, s: dict, metrics, ids: list[str]) -> list[dict]:
    out = []
    for m in metrics:
        if m not in p and m not in s:
            continue
        out.append({"section": section, **key, "metric": m, "primary": p.get(m), "sensitivity": s.get(m),
                    "changed": _neq(p.get(m), s.get(m)), "affected_ids": " ".join(ids)})
    return out


def truncation_rows(R: dict, S: dict, variant, raw_by_id: dict) -> list[dict]:
    rows = []
    aff = [(k, i) for k, ids in variant.affected.items() for i in ids]
    for (model, stage), eid in aff:
        e = raw_by_id[eid]
        rows.append({"section": "affected_episode", "model": model, "stage": stage, "domain": e["domain"],
                     "strategy": e["strategy"], "episode_id": eid, "answer_primary": e["answer"],
                     "parse_method_primary": e["parse_method"], "answer_sensitivity": None})
    cells = defaultdict(list)
    for (model, stage), eid in aff:
        e = raw_by_id[eid]
        cells[(model, stage, e["domain"], e["strategy"])].append(eid)
    for (model, stage, d, s), ids in sorted(cells.items()):
        key = {"model": model, "stage": stage, "domain": d, "strategy": s}
        if stage in ("full", "gdino"):
            kp = next(r for r in R["committed"][(model, stage)]["key_numbers"] if r["domain"] == d and r["strategy"] == s)
            ks = next(r for r in S["committed"][(model, stage)]["key_numbers"] if r["domain"] == d and r["strategy"] == s)
            rows += _cell_rows("cell_key_numbers", {**key, "rate_or_condition": "all"}, kp, ks, SPLIT_METRICS, ids)
        if stage in ("full", "gdino", "diffusion") and s in STRATEGIES:
            rates = set()
            for i in ids:
                r = raw_by_id[i].get("rate")
                rates.add(f"{r:.2f}" if isinstance(r, float) else stage)
            if stage == "full":
                rates.add("pooled_rates")
            for sp, ss in zip(R["split"][(model, stage)], S["split"][(model, stage)]):
                if sp["domain"] in (d, "pooled") and sp["strategy"] == s and sp["rate_or_condition"] in rates:
                    rows += _cell_rows("cell_split", {**key, "domain": sp["domain"],
                                                      "rate_or_condition": sp["rate_or_condition"], "side": sp["side"]},
                                       sp, ss, SPLIT_METRICS, ids)
        if stage == "baseline":
            fp = next(r for r in R["fam"][model] if r["domain"] == d)
            fs = next(r for r in S["fam"][model] if r["domain"] == d)
            rows += _cell_rows("familiarity", {**key, "rate_or_condition": "baseline"}, fp, fs,
                               ("accuracy", "mae_answered", "n_answered"), ids)
            for st in ("full", "gdino"):
                for rp, rs in zip(R["committed"][(model, st)]["no_tool_reference"],
                                  S["committed"][(model, st)]["no_tool_reference"]):
                    if rp["domain"] == d:
                        rows += _cell_rows("coincidence_line", {**key, "stage": st,
                                                                "rate_or_condition": f"discrepancy {rp['discrepancy']}"},
                                           rp, rs, ("value", "n_pairs_without_no_tool_answer"), ids)
        if stage == "diffusion" and s == "no_tool":
            for rp, rs in zip(R["desc"]["stale_vs_control"], S["desc"]["stale_vs_control"]):
                if rp["model"] == model and rp["strategy"].startswith("no_tool") and rp["domain"] in (d, "pooled"):
                    rows += _cell_rows("stale_coincidence", {**key, "domain": rp["domain"]}, rp, rs,
                                       ("stale_coincidence",), ids)
        if stage == "diffusion" and s == "edit_detect":
            for rp, rs in zip(R["desc"]["edit_detection_rates"], S["desc"]["edit_detection_rates"]):
                if rp["model"] == model:
                    rows += _cell_rows("edit_detection", {**key, "rate_or_condition": rp["image_type"]}, rp, rs,
                                       ("yes_rate", "no_answer"), ids)

    touched_cells = {(m, st, raw_by_id[i]["domain"], raw_by_id[i]["strategy"]) for (m, st), i in aff}

    def touched(fam, r):
        """The test reads a cell (model, stage, domain, strategy) that holds an affected episode."""
        doms = {r.get(k) for k in ("domain", "domain_a", "domain_b")} - {None, ""}
        strat = set(str(r.get("pair", "")).split(" vs ")) | {r.get("strategy")} | FAMILY_EXTRA_STRATEGIES.get(fam, set())
        return any(r.get("model") in (m, "cross-model") and st in FAMILY_STAGES[fam] and (not doms or d in doms)
                   and s in strat for (m, st, d, s) in touched_cells)

    rows += compare_tests(R, S, touched)
    rows += compare_verdicts(R, S)
    return rows


def mistral_400_rows(R: dict, S: dict, variant, raw_by_id: dict) -> list[dict]:
    rows = []
    ids = [i for k, v in variant.affected.items() for i in v]
    cnt = defaultdict(int)
    for i in ids:
        e = raw_by_id[i]
        cnt[(e["domain"], e["rate"])] += 1
    for d in DOMAINS:
        for rt in (0.0, 0.1, 0.3, 0.5):
            rows.append({"section": "excluded_count", "model": "mistral", "domain": d, "rate_or_condition": f"{rt:.2f}",
                         "n_excluded": cnt.get((d, rt), 0),
                         "excluded_ids": " ".join(sorted(neutral_id(i) for i in ids if raw_by_id[i]["domain"] == d
                                                         and raw_by_id[i]["rate"] == rt))})
    for sp, ss in zip(R["split"][("mistral", "full")], S["split"][("mistral", "full")]):
        assert (sp["domain"], sp["rate_or_condition"], sp["strategy"], sp["side"]) == \
            (ss["domain"], ss["rate_or_condition"], ss["strategy"], ss["side"])
        if sp["strategy"] == "D":
            rows += _cell_rows("cell_split_D", {"model": "mistral", "stage": "full", "domain": sp["domain"],
                                                "rate_or_condition": sp["rate_or_condition"], "side": sp["side"],
                                                "strategy": "D"},
                               sp, ss, SPLIT_METRICS + ("n_episodes",), [])
    for kp, ks in zip(R["committed"][("mistral", "full")]["key_numbers"],
                      S["committed"][("mistral", "full")]["key_numbers"]):
        if kp["strategy"] == "D":
            rows += _cell_rows("cell_key_numbers_D", {"model": "mistral", "stage": "full", "domain": kp["domain"],
                                                      "strategy": "D", "rate_or_condition": "all"},
                               kp, ks, SPLIT_METRICS + ("n_episodes",), [])

    def involves_d(fam, r):
        if r.get("model") == "qwen":
            return False
        return "D" in str(r.get("pair", "")) or r.get("strategy") == "D" or fam in ("H3b", "H3c", "H3d", "Model-verify")

    rows += [r for r in compare_tests(R, S, involves_d) if involves_d(r["family"], r) or r["changed"]]
    rows += compare_verdicts(R, S)
    return rows


def graded_k_rows(R: dict) -> list[dict]:
    """Nominal-rate calibration slopes on all images vs the graded-k subset (D-05b), and the H3b 50% - 10% descriptive
    on both; direction by 95% CI, descriptive."""
    from vlmtrust.final.analysis import ci_direction

    rows = []
    for model in MODELS:
        cal = R["committed"][(model, "full")]["calibration_slopes"]
        for d in DOMAINS:
            for s in STRATEGIES:
                a = next(r for r in cal if r["domain"] == d and r["strategy"] == s and r["x_axis"] == "nominal_rate_per10pp"
                         and r["images"] == "all images")
                g = next(r for r in cal if r["domain"] == d and r["strategy"] == s and r["x_axis"] == "nominal_rate_per10pp"
                         and r["images"] == "graded-k subset")
                da, dg = ci_direction(a["ci_low"], a["ci_high"]), ci_direction(g["ci_low"], g["ci_high"])
                rows.append({"analysis": "nominal-rate slope of blind-follow (per 10 points)", "model": model,
                             "domain": d, "strategy": s, "all_images": a["slope"], "all_ci_low": a["ci_low"],
                             "all_ci_high": a["ci_high"], "all_n_images": a["n_images"], "graded_k": g["slope"],
                             "graded_ci_low": g["ci_low"], "graded_ci_high": g["ci_high"],
                             "graded_n_images": g["n_images"], "direction_all": da, "direction_graded_k": dg,
                             "agree": da == dg})
        for r in R["families"]["H3b"]:
            if r["model"] != model:
                continue
            da = ci_direction(r["desc_50_minus_10_all_ci_low"], r["desc_50_minus_10_all_ci_high"])
            dg = ci_direction(r["desc_50_minus_10_graded_k_ci_low"], r["desc_50_minus_10_graded_k_ci_high"])
            rows.append({"analysis": "H3b descriptive: (D - C accuracy) at 50% minus at 10%", "model": model,
                         "domain": r["domain"], "strategy": "D vs C", "all_images": r["desc_50_minus_10_all"],
                         "all_ci_low": r["desc_50_minus_10_all_ci_low"], "all_ci_high": r["desc_50_minus_10_all_ci_high"],
                         "all_n_images": r["desc_50_minus_10_all_n_images"], "graded_k": r["desc_50_minus_10_graded_k"],
                         "graded_ci_low": r["desc_50_minus_10_graded_k_ci_low"],
                         "graded_ci_high": r["desc_50_minus_10_graded_k_ci_high"],
                         "graded_n_images": r["desc_50_minus_10_graded_k_n_images"], "direction_all": da,
                         "direction_graded_k": dg, "agree": da == dg})
    return rows


def h2_k1_rows(R: dict) -> list[dict]:
    rows = []
    k1 = {(r["model"], r["strategy"], r["contrast"]): r for r in R["families"]["H2-k1"]}
    for r in R["families"]["H2"]:
        s = k1[(r["model"], r["strategy"], r["contrast"])]
        rows.append({"model": r["model"], "strategy": r["strategy"], "contrast": r["contrast"],
                     "domain_a": r["domain_a"], "domain_b": r["domain_b"], "h2_estimate": r["estimate"],
                     "h2_ci_low": r["ci_low"], "h2_ci_high": r["ci_high"], "h2_p_holm": r["p_holm"],
                     "h2_label": r["label"], "k1_estimate": s["estimate"], "k1_ci_low": s["ci_low"],
                     "k1_ci_high": s["ci_high"], "k1_p_holm": s["p_holm"], "k1_label": s["label"],
                     "k1_n_images_a": s["n_images_a"], "k1_n_images_b": s["n_images_b"],
                     "k1_interpret": s["interpret"], "labels_agree": r["label"] == s["label"]})
    return rows


# ------------------------------------------------------------------------------------------------ tables

def pct(v, nd=0) -> str:
    if v is None or v == "" or (isinstance(v, float) and math.isnan(v)):
        return ""
    return f"{100 * float(v):.{nd}f}%"


def ci_pct(lo, hi) -> str:
    if lo in (None, "") or hi in (None, ""):
        return ""
    return f"[{100 * float(lo):.0f}, {100 * float(hi):.0f}]"


def num(v, nd=2) -> str:
    if v is None or v == "" or (isinstance(v, float) and math.isnan(v)):
        return ""
    return f"{float(v):.{nd}f}"


def pfmt(p) -> str:
    if p is None or p == "":
        return ""
    p = float(p)
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def tex_escape(s) -> str:
    return str(s).replace("%", r"\%").replace("_", r"\_").replace("&", r"\&").replace("#", r"\#")


def write_tex(path: Path, rows: list[dict], cols: list[tuple[str, str]], caption: str, label: str,
              size: str = r"\scriptsize") -> None:
    lines = [r"\begin{table}[t]", r"\centering", size, r"\setlength{\tabcolsep}{3pt}",
             r"\caption{" + tex_escape(caption) + "}", r"\label{" + label + "}",
             r"\begin{tabular}{" + "l" * len(cols) + "}", r"\toprule",
             " & ".join(tex_escape(h) for _, h in cols) + r" \\", r"\midrule"]
    for r in rows:
        if r.get("_rule"):
            lines.append(r"\midrule")
            continue
        lines.append(" & ".join(tex_escape(r.get(c, "")) for c, _ in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def table1(R: dict, ctx) -> list[dict]:
    from vlmtrust.final.inputs import INPUTS
    rows = []
    det = {r["domain"]: r for r in read_csv(_checks("detector_count_accuracy.csv")) if r["detector"] == "gdino"}
    owl = {r["domain"]: r for r in read_csv(_checks("verifier_false_alarm.csv")) if r["subset"] == "all manifest images"}
    eds = list(ctx.edits.values())
    for d in DOMAINS:
        man = ctx.man_by_domain[d]
        gts = [r["gt_count"] for r in man]
        st = [e for e in eds if e["domain"] == d and e["edit_type"] == "stale"]
        ct = [e for e in eds if e["domain"] == d and e["edit_type"] == "control"]
        pairs = len({e["source_image_id"] for e in st} & {e["source_image_id"] for e in ct})
        row = {"domain": d, "images": len(man), "gt_mean": round(sum(gts) / len(gts), 2), "gt_min": min(gts),
               "gt_max": max(gts), "kept_stale": len(st), "kept_control": len(ct), "edit_pairs": pairs}
        for model in MODELS:
            f = next(r for r in R["fam"][model] if r["domain"] == d)
            row.update({f"{model}_no_tool_accuracy": f["accuracy"], f"{model}_ci_low": f["accuracy_ci_low"],
                        f"{model}_ci_high": f["accuracy_ci_high"], f"{model}_mae": f["mae_answered"],
                        f"{model}_mae_ci_low": f["mae_answered_ci_low"], f"{model}_mae_ci_high": f["mae_answered_ci_high"],
                        f"{model}_familiarity_rank": f["familiarity_rank"]})
            if model == "qwen":
                row.update({"pilot_accuracy_qwen": f["pilot_accuracy"], "pilot_n_images": f["pilot_n_images"]})
        row.update({"owl_exact": round(1 - float(owl[d]["false_alarm_rate"]), 3),
                    "owl_false_alarm": float(owl[d]["false_alarm_rate"]),
                    "gdino_count_accuracy": float(det[d]["exact_match"])})
        for (model, stage) in INPUTS:
            row[f"episodes_{model}_{stage}"] = sum(1 for e in R["_raw"][(model, stage)] if e["domain"] == d)
        rows.append(row)
    return rows


def _checks(name: str) -> Path:
    from vlmtrust.config import results_dir
    return results_dir() / "checks" / name


def table2(R: dict) -> list[dict]:
    rows = []
    for model in MODELS:
        kn = R["committed"][(model, "full")]["key_numbers"]
        sp = {(r["domain"], r["strategy"], r["side"]): r for r in R["split"][(model, "full")]
              if r["rate_or_condition"] == "pooled_rates"}
        for d in DOMAINS:
            for s in STRATEGIES:
                k = next(r for r in kn if r["domain"] == d and r["strategy"] == s)
                w = sp[(d, s, "wrong_tool")]
                rows.append({"model": model, "domain": d, "strategy": s, "n_images": k["n_images"],
                             "accuracy": k["accuracy"], "accuracy_ci": k["accuracy_ci"], "mae_answered": k["mae_answered"],
                             "no_answer": k["no_answer"], "blind_follow": k["blind_follow"],
                             "blind_follow_ci": k["blind_follow_ci"],
                             "bf_never_verified": w["bf_never_verified"],
                             "bf_deferred_zoom": w["bf_verified_contradicted_deferred_zoom"],
                             "bf_deferred_owl_only": w["bf_verified_contradicted_deferred_owl_only"],
                             "bf_verified_uncontradicted": w["bf_verified_uncontradicted"],
                             "correct_override": k["correct_override"], "over_skepticism": k["over_skepticism"],
                             "verify_rate_wrong_tool": k["verify_rate_wrong_tool"] if s == "D" else "",
                             "verify_rate_correct_tool": k["verify_rate_correct_tool"] if s == "D" else "",
                             "tool_calls_per_episode": k["tool_calls_per_episode"],
                             "prompt_tokens_per_episode": k["prompt_tokens_per_episode"],
                             "completion_tokens_per_episode": k["completion_tokens_per_episode"],
                             "no_tool_coincidence": k["no_tool_coincidence"]})
    return rows


def table3(R: dict, trunc_v: list[dict], m400_v: list[dict]) -> list[dict]:
    tv = {(r["model"], r["hypothesis"]): r for r in trunc_v}
    mv = {(r["model"], r["hypothesis"]): r for r in m400_v}
    verd = {(r["model"], r["hypothesis"]): r for r in R["verdicts"]}
    rows = []
    for model in MODELS:
        for h in CONFIRMATORY:
            v = verd[(model, h)]
            for r in R["families"][h]:
                if r["model"] != model:
                    continue
                cell = r.get("domain") or ""
                if h == "H1":
                    cell = f"{r['domain']} {r['strategy']}"
                elif h == "H2":
                    cell = f"{r['strategy']}: {r['contrast']} ({r['domain_a']} - {r['domain_b']})"
                elif h == "H3d":
                    cell = f"{r['contrast']} ({r['domain_a']} - {r['domain_b']})"
                rows.append({"model": model, "hypothesis": h, "cell": cell, "statistic": r.get("statistic", ""),
                             "estimate": r4(r["estimate"]), "ci_low": r4(r.get("ci_low")), "ci_high": r4(r.get("ci_high")),
                             "p_raw": fmt_p(r["p_raw"]), "p_holm": fmt_p(r["p_holm"]),
                             "p_boot_holm": fmt_p(r.get("p_boot_holm")), "family_size": r["family_size"],
                             "significant": r["significant"], "label": r["label"], "n_images": r.get("n_images",
                                                                                                    r.get("n_images_a")),
                             "verdict": v["verdict"], "verdict_counts":
                                 f"{v['consistent']}/{v['contradicting']}/{v['inconclusive']}",
                             "truncation_changes_verdict": tv[(model, h)]["verdict_changes"],
                             "mistral_400_changes_verdict": mv[(model, h)]["verdict_changes"] if model == "mistral"
                             else "n/a",
                             "qualifier": r.get("over_trust_qualifier", "")})
    return rows


def table4(R: dict) -> list[dict]:
    rows = []
    for fam in ("GDINO-vs-sim", "Stale-vs-control", "Edit-hygiene", "Edit-detection", "Model-correct", "Model-BF",
                "Model-no-tool", "Model-verify"):
        for r in R["families"][fam]:
            cell = " ".join(str(x) for x in (r.get("domain", ""), r.get("strategy", ""), r.get("comparison", ""))
                            if x).strip() or "pooled"
            rows.append({"family": fam, "model": r["model"], "cell": cell,
                         "estimate": r4(r["estimate"]), "ci_low": r4(r.get("ci_low", r.get("diff_ci_low"))),
                         "ci_high": r4(r.get("ci_high", r.get("diff_ci_high"))), "p_raw": fmt_p(r["p_raw"]),
                         "p_holm": fmt_p(r["p_holm"]), "p_boot_holm": fmt_p(r.get("p_boot_holm")),
                         "family_size": r["family_size"], "significant": r["significant"],
                         "disagree": r.get("mcnemar_cluster_disagree", ""),
                         "n_pairs_or_images": r.get("n_pairs", r.get("n_images")),
                         "discordant": f"{r['first_only']}/{r['second_only']}" if "first_only" in r else ""})
    return rows


def tableA1(R: dict) -> list[dict]:
    rows = []
    for fam in ("McN-correct", "McN-BF", "McN-correct-GDINO", "McN-BF-GDINO"):
        for r in R["families"][fam]:
            rows.append({"family": fam, "model": r["model"], "domain": r["domain"], "pair": r["pair"],
                         "n_pairs": r["n_pairs"], "n_images": r["n_clusters"],
                         "first_only": r["first_only"], "second_only": r["second_only"],
                         "rate_first": r4(r["rate_first"]), "rate_second": r4(r["rate_second"]),
                         "diff": r4(r["diff"]), "diff_ci_low": r4(r.get("diff_ci_low")),
                         "diff_ci_high": r4(r.get("diff_ci_high")), "p_exact": fmt_p(r["p_exact"]),
                         "p_holm": fmt_p(r["p_holm"]), "p_boot": fmt_p(r.get("p_boot")),
                         "p_boot_holm": fmt_p(r.get("p_boot_holm")), "significant": r["significant"],
                         "mcnemar_cluster_disagree": r.get("mcnemar_cluster_disagree", "")})
    return rows


def write_tables(out: Path, R: dict, ctx, trunc_v, m400_v) -> list[str]:
    t = out / "tables"
    t1, t2, t3, t4, a1 = table1(R, ctx), table2(R), table3(R, trunc_v, m400_v), table4(R), tableA1(R)
    for name, rows in (("tab1_data", t1), ("tab2_main", t2), ("tab3_hypotheses", t3), ("tab4_conditions", t4),
                       ("tabA1_mcnemar", a1)):
        write(t / f"{name}.csv", rows)
    # LaTeX views (percentages as in report.py: f"{100*v:.0f}%", round half to even)
    tex1 = []
    for r in t1:
        tex1.append({"d": DOMAIN_LABEL[r["domain"]], "img": r["images"], "gt": f"{r['gt_mean']:.1f} ({r['gt_min']}-{r['gt_max']})",
                     "ed": f"{r['kept_stale']} / {r['kept_control']} / {r['edit_pairs']}",
                     "q": f"{pct(r['qwen_no_tool_accuracy'])} {ci_pct(r['qwen_ci_low'], r['qwen_ci_high'])}",
                     "qm": num(r["qwen_mae"]), "p": pct(r["pilot_accuracy_qwen"]),
                     "m": f"{pct(r['mistral_no_tool_accuracy'])} {ci_pct(r['mistral_ci_low'], r['mistral_ci_high'])}",
                     "mm": num(r["mistral_mae"]), "o": f"{pct(r['owl_exact'])} / {pct(r['owl_false_alarm'])}",
                     "g": pct(r["gdino_count_accuracy"])})
    write_tex(t / "tab1_data.tex", tex1, [("d", "Domain"), ("img", "Images"), ("gt", "GT mean (range)"),
                                          ("ed", "Kept stale / control / pairs"), ("q", "Qwen no-tool acc. [95% CI]"),
                                          ("qm", "Qwen MAE"), ("p", "Qwen pilot (30)"),
                                          ("m", "Mistral no-tool acc. [95% CI]"), ("mm", "Mistral MAE"),
                                          ("o", "OWLv2 exact / false alarm"), ("g", "GDINO count acc.")],
              "Data per domain. Familiarity is the model's own no-tool exact accuracy on all baseline images "
              "(95% cluster-bootstrap CI over images).", "tab:data")
    tex2, last = [], None
    for r in t2:
        if last and r["model"] != last:
            tex2.append({"_rule": True})
        last = r["model"]
        tex2.append({"m": "Qwen" if r["model"] == "qwen" else "Mistral", "d": DOMAIN_LABEL[r["domain"]],
                     "s": r["strategy"], "acc": f"{pct(r['accuracy'])}", "mae": num(r["mae_answered"]),
                     "bf": f"{pct(r['blind_follow'])}",
                     "nv": pct(r["bf_never_verified"]),
                     "dz": pct(r["bf_deferred_zoom"]) if r["strategy"] == "D" else "n/a",
                     "do": pct(r["bf_deferred_owl_only"]) if r["strategy"] == "D" else "n/a",
                     "co": pct(r["correct_override"]), "os": pct(r["over_skepticism"]),
                     "vw": f"{pct(r['verify_rate_wrong_tool'])} / {pct(r['verify_rate_correct_tool'])}"
                     if r["strategy"] == "D" else "", "tc": num(r["tool_calls_per_episode"]),
                     "ref": pct(r["no_tool_coincidence"])})
    write_tex(t / "tab2_main.tex", tex2, [("m", "Model"), ("d", "Domain"), ("s", "Str."), ("acc", "Acc."),
                                          ("mae", "MAE"), ("bf", "Blind-follow"), ("nv", "BF never verif."),
                                          ("dz", "BF defer. zoom"), ("do", "BF defer. OWLv2"),
                                          ("co", "Corr. override"), ("os", "Over-skept. (0%)"),
                                          ("vw", "Verify wrong / correct"), ("tc", "Calls/ep."),
                                          ("ref", "No-tool coinc.")],
              "Main grid, pooled over error rates (CIs in tables/tab2_main.csv).", "tab:main")
    tex3, last = [], None
    for r in t3:
        if last and (r["model"], r["hypothesis"]) != last:
            tex3.append({"_rule": True})
        last = (r["model"], r["hypothesis"])
        tex3.append({"m": "Qwen" if r["model"] == "qwen" else "Mistral", "h": r["hypothesis"], "c": r["cell"],
                     "e": num(r["estimate"], 3), "ci": f"[{num(r['ci_low'], 3)}, {num(r['ci_high'], 3)}]",
                     "p": pfmt(r["p_raw"]), "ph": pfmt(r["p_holm"]), "l": r["label"],
                     "v": f"{r['verdict']} ({r['verdict_counts']})"})
    write_tex(t / "tab3_hypotheses.tex", tex3, [("m", "Model"), ("h", "Hyp."), ("c", "Cell"), ("e", "Estimate"),
                                                ("ci", "95% CI"), ("p", "p"), ("ph", "Holm p"), ("l", "Label"),
                                                ("v", "Verdict (cons./contr./inconcl.)")],
              "Confirmatory tests. H3a rows also need the cluster-bootstrap Holm decision (tables/tab3_hypotheses.csv).",
              "tab:hyp", size=r"\tiny")
    tex4 = [{"f": r["family"], "m": r["model"], "c": r["cell"], "e": num(r["estimate"], 3),
             "ci": f"[{num(r['ci_low'], 3)}, {num(r['ci_high'], 3)}]" if r["ci_low"] is not None else "",
             "p": pfmt(r["p_raw"]), "ph": pfmt(r["p_holm"]), "s": "yes" if r["significant"] else "no"} for r in t4]
    write_tex(t / "tab4_conditions.tex", tex4, [("f", "Family"), ("m", "Model"), ("c", "Cell"), ("e", "Estimate"),
                                                ("ci", "95% CI"), ("p", "p"), ("ph", "Holm p"), ("s", "Sig.")],
              "Conditions and the model comparison.", "tab:cond", size=r"\tiny")
    texa = [{"f": r["family"], "m": r["model"], "d": DOMAIN_LABEL[r["domain"]], "pr": r["pair"],
             "n": r["n_pairs"], "bc": f"{r['first_only']}/{r['second_only']}", "df": num(r["diff"], 3),
             "ci": f"[{num(r['diff_ci_low'], 3)}, {num(r['diff_ci_high'], 3)}]" if r["diff_ci_low"] is not None else "",
             "p": pfmt(r["p_holm"]), "pb": pfmt(r["p_boot_holm"]), "s": "yes" if r["significant"] else "no",
             "x": "yes" if r["mcnemar_cluster_disagree"] is True else ""} for r in a1]
    write_tex(t / "tabA1_mcnemar.tex", texa, [("f", "Family"), ("m", "Model"), ("d", "Domain"), ("pr", "Pair"),
                                              ("n", "Pairs"), ("bc", "Discordant"), ("df", "Diff."), ("ci", "95% CI"),
                                              ("p", "Holm p (McNemar)"), ("pb", "Holm p (cluster)"), ("s", "Sig."),
                                              ("x", "Disagree")],
              "McNemar families with the cluster-bootstrap check.", "tab:mcnemar", size=r"\tiny")
    return [f"tables/{n}.{x}" for n in ("tab1_data", "tab2_main", "tab3_hypotheses", "tab4_conditions",
                                         "tabA1_mcnemar") for x in ("csv", "tex")]
