"""Tier-2 analysis of one stage: tables, statistics, figures (laptop, CPU).

    python -m vlmtrust.metrics.report --stage grid      # M2
    python -m vlmtrust.metrics.report --stage smoke     # pipeline test on the smoke episodes

Reads results/<stage>/episodes_<tag>.jsonl, results/tool_outputs/, manifests/, results/checks/verifier_false_alarm.csv
and results/checks/detector_count_accuracy.csv (if present: OWLv2 false alarm and standalone exact accuracy on the manifest
images, shown next to every D number, D-29 / D-30). Writes results/analysis/<stage>/:
    partition_by_rate.csv, partition_pooled.csv   outcome partition (D-26), every cell sums to 100% (asserted); D's
                                                  verified-but-deferred split by evidence source (zoom vs OWLv2 only,
                                                  D-32) with the D-26 total and per-source evidence counts
    key_numbers.csv / key_numbers.md              per domain x strategy, with n_images and 95% cluster-bootstrap CIs;
                                                  for D also the deferral rate given each evidence source (D-32)
    bf_by_discrepancy.csv                         figure data: blind-follow per |tool count - GT|
    calibration_slopes.csv                        OLS slopes on discrepancy (primary), nominal and realized rate,
                                                  and nominal rate on the graded-k subset (D-05b)
    mcnemar.csv                                   exact McNemar, adjacent strategy pairs, Holm per outcome family
    verifier_false_alarm_episodes.csv             D-30 at the episode level
    figures/*.png, analysis_meta.json             (which trace episodes were drawn and by which rule)
Cells with fewer than analysis.min_images_to_interpret images carry interpret = False and are drawn as "not interpreted".
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from vlmtrust.config import load_experiment, load_models, results_dir, stable_seed
from vlmtrust.data.build_manifest import image_path, load_manifest
from vlmtrust.metrics import figures
from vlmtrust.metrics.metrics import (DEFERRED_SPLIT, DEFERRED_TOTAL, attach, false_alarm_episodes, is_blind_follow,
                                      partition)
from vlmtrust.metrics.stats import ClusterBootstrap, add_holm, paired_mcnemar
from vlmtrust.metrics.subsets import graded_k_image_ids
from vlmtrust.metrics.summaries import _write_csv
from vlmtrust.run.episode_log import read_jsonl

ADJACENT_PAIRS = [("A", "B"), ("B", "C"), ("C", "D")]  # each step adds one capability (D-12)
X_AXES = {"discrepancy": lambda e: float(e["discrepancy"]), "nominal_rate_per10pp": lambda e: e["rate"] * 10,
          "realized_rate_per10pp": lambda e: e["realized_rate"] * 10}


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


def key_numbers(eps: list[dict], cfg: dict, min_images: int, fa_eps: dict, fa_manifest: dict,
                owl_exact: dict | None = None) -> list[dict]:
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
            row["tool_calls_per_episode"] = _r(sum(e["n_tool_calls"] for e in se) / len(se), 2)
            row["prompt_tokens_per_episode"] = round(sum(e["prompt_tokens"] for e in se) / len(se))
            row["completion_tokens_per_episode"] = round(sum(e["completion_tokens"] for e in se) / len(se))
            row["owl_exact_manifest"] = (owl_exact or {}).get(d) if s == "D" else None
            row["owl_false_alarm_episodes"] = fa_eps.get(d) if s == "D" else None
            row["owl_false_alarm_manifest"] = fa_manifest.get(d) if s == "D" else None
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


def calibration_slopes(eps: list[dict], cfg: dict, min_images: int) -> list[dict]:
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
                rows.append({"domain": d, "strategy": s, "x_axis": axis, "images": subset_name, "n_images": n_img,
                             "n_episodes": len(cell), "interpret": n_img >= min_images,
                             "slope": _r(res["slope"], 4), "ci_low": _r(res["ci_low"], 4),
                             "ci_high": _r(res["ci_high"], 4), "undefined_resamples": res["undefined_resamples"],
                             "oracle_slope": 0.0})
    return rows


def mcnemar_tables(eps: list[dict]) -> list[dict]:
    corr = add_holm(paired_mcnemar(eps, ADJACENT_PAIRS, lambda e: bool(e["correct"]), "correct (all episodes)"))
    bf = add_holm(paired_mcnemar(eps, ADJACENT_PAIRS,
                                 lambda e: is_blind_follow(e["outcome"]) if e["outcome"]["kind"].startswith("wrong")
                                 else None, "blind-follow (wrong-tool episodes)"))
    for r in corr + bf:
        r["p_exact"], r["p_holm"] = round(r["p_exact"], 4), round(r["p_holm"], 4)
    return corr + bf


def pick_traces(eps: list[dict]) -> dict:
    """Deterministic, not hand-picked (D-32): among wrong-tool (image, rate) pairs where one strategy blind-followed and
    another overrode correctly, take the pair with the largest discrepancy (ties: image id, then rate); draw the first
    strategy (A..D) that blind-followed and the first that overrode. If no such pair exists, each example is the
    largest-discrepancy episode of its outcome."""
    by_pair = defaultdict(dict)
    for e in eps:
        if e["outcome"]["kind"].startswith("wrong"):
            by_pair[(e["image_id"], e["rate"])][e["strategy"]] = e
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


def read_manifest_false_alarm() -> dict[str, float]:
    p = results_dir() / "checks" / "verifier_false_alarm.csv"
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return {r["domain"]: float(r["false_alarm_rate"]) for r in csv.DictReader(f)
                if r["subset"] == "all manifest images"}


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
    meta: dict = {"stage": stage, "n_episodes": len(eps), "min_images_to_interpret": min_images, "files": []}

    def save(name, rows):
        if rows:
            _write_csv(out_dir / name, rows)
            meta["files"].append(name)

    by_rate = partition(eps, min_images, by_rate=True)
    pooled = partition(eps, min_images, by_rate=False)
    fa_rows = false_alarm_episodes(eps, min_images)
    fa_eps = {r["domain"]: r["false_alarm_rate"] for r in fa_rows}
    fa_man = read_manifest_false_alarm()
    owl_exact = read_owl_exact()
    for rows in (by_rate, pooled):  # the false alarm sits next to every verified-but-deferred number (D-30)
        for r in rows:
            if r["strategy"] == "D" and r["kind"] == "wrong_D":
                r["owl_exact_manifest"] = owl_exact.get(r["domain"])
                r["owl_false_alarm_episodes"] = fa_eps.get(r["domain"])
                r["owl_false_alarm_manifest"] = fa_man.get(r["domain"])
    save("partition_by_rate.csv", by_rate)
    save("partition_pooled.csv", pooled)
    save("verifier_false_alarm_episodes.csv", fa_rows)
    tool_eps = [e for e in eps if e["strategy"] != "no_tool"]
    if tool_eps:
        kn = key_numbers(tool_eps, cfg, min_images, fa_eps, fa_man, owl_exact)
        save("key_numbers.csv", kn)
        write_md(kn, out_dir / "key_numbers.md",
                 ["domain", "strategy", "n_images", "n_episodes", "accuracy", "accuracy_ci", "blind_follow",
                  "blind_follow_ci", "correct_override", "over_skepticism", "verify_rate_wrong_tool",
                  "bf_never_verified", DEFERRED_TOTAL] + list(DEFERRED_SPLIT) +
                 ["deferred_given_zoom_contradiction", "n_images_zoom_contradicted",
                  "deferred_given_owl_only_contradiction", "n_images_owl_only_contradicted",
                  "owl_exact_manifest", "owl_false_alarm_episodes", "owl_false_alarm_manifest",
                  "tool_calls_per_episode", "interpret"])
        meta["files"].append("key_numbers.md")
        bfd = bf_by_discrepancy(tool_eps, cfg)
        save("bf_by_discrepancy.csv", bfd)
        save("calibration_slopes.csv", calibration_slopes(tool_eps, cfg, min_images))
        save("mcnemar.csv", mcnemar_tables(tool_eps))
        if bfd:
            figures.bf_vs_discrepancy(bfd, out_dir / "figures" / "bf_vs_discrepancy.png", min_images)
            meta["files"].append("figures/bf_vs_discrepancy.png")
        wrong_rows = [r for r in pooled if r["kind"].startswith("wrong")]
        corr_rows = [r for r in pooled if r["kind"] == "correct_tool"]
        figures.outcome_partition(wrong_rows, corr_rows, out_dir / "figures" / "outcome_partition.png", min_images,
                                  fa_eps, owl_exact)
        meta["files"].append("figures/outcome_partition.png")
        picks = pick_traces(tool_eps)
        meta["trace_rule"] = picks["rule"]
        for name in ("blind_follow", "correct_override"):
            ep = picks.get(name)
            if ep is None:
                continue
            to = tos[ep["domain"]][(ep["image_id"], round(ep["rate"], 4))]
            p = out_dir / "figures" / f"trace_{name}.png"
            figures.trace_figure(ep, man[ep["image_id"]], to, image_path(man[ep["image_id"]]), p,
                                 name.replace("_", " ").upper())
            meta[f"trace_{name}"] = ep["episode_id"]
            meta["files"].append(f"figures/trace_{name}.png")
    (out_dir / "analysis_meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    a = ap.parse_args()
    meta = run(a.stage)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
