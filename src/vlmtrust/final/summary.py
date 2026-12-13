"""key_numbers.{csv,md} and M3_SUMMARY.md, built only from the files under results/final/ (D-43 h).

Every number written here is copied as stored from a CSV under results/final/ and printed next to the path of that
CSV (paths relative to results/final/). Nothing is recomputed from episodes; counts of rows are labeled as such. The
integrity verdicts (PASS/FAIL) come from integrity/<model>_<stage>.json.

    python -m vlmtrust.final.summary            # rebuild the three files from the CSVs and update analysis_meta.json
"""
from __future__ import annotations

import csv
import glob
import json
from pathlib import Path

from vlmtrust.final.boot import ALPHA
from vlmtrust.final.inputs import write_json

MODELS = ("qwen", "mistral")
MODEL_LABEL = {"qwen": "Qwen2.5-VL-7B (AWQ)", "mistral": "Mistral Small 3.2"}
STAGES = ("full", "baseline", "gdino", "diffusion")
DOMAINS = ("coco", "aerial", "industrial")
STRATEGIES = ("A", "B", "C", "D")
CONFIRMATORY = ("H1", "H2", "H3a", "H3b", "H3c", "H3d")
FAMILIES = ("McN-correct", "McN-BF", "McN-correct-GDINO", "McN-BF-GDINO", "H1", "H2", "H2-k1", "H3a", "H3b", "H3c",
            "H3d", "GDINO-vs-sim", "Stale-vs-control", "Edit-hygiene", "Edit-detection", "Model-correct", "Model-BF",
            "Model-no-tool", "Model-verify")


# ------------------------------------------------------------------------------------------------ reading

class Src:
    """Reads CSVs under the results root and remembers which files were cited."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.cited: set[str] = set()

    def rows(self, rel: str) -> list[dict]:
        with open(self.root / rel, encoding="utf-8", newline="") as f:
            out = list(csv.DictReader(f))
        self.cited.add(rel)
        return out

    def one(self, rel: str, **match) -> dict:
        hits = [r for r in self.rows(rel) if all(str(r.get(k)) == str(v) for k, v in match.items())]
        if len(hits) != 1:
            raise ValueError(f"{rel}: expected one row for {match}, found {len(hits)}")
        return hits[0]


def ci(r: dict, lo: str = "ci_low", hi: str = "ci_high") -> str:
    if r.get(lo) in (None, "") or r.get(hi) in (None, ""):
        return "n/a"
    return f"[{r[lo]}, {r[hi]}]"


def cell(c) -> str:
    """A markdown table cell; a literal pipe (episode ids, |tool - GT|) is escaped so the row keeps its columns."""
    return "" if c is None else str(c).replace("|", "\\|")


def table(header: list[str], body: list[list]) -> list[str]:
    out = ["| " + " | ".join(cell(h) for h in header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(cell(c) for c in row) + " |" for row in body]
    return out


def src(rel: str) -> str:
    return f"`{rel}`"


# ------------------------------------------------------------------------------------------------ key numbers

def key_numbers(s: Src) -> list[dict]:
    """The 10 numbers the report leads with. Each is one cell of one CSV, copied as stored."""
    k = []

    def add(key, statement, rel, match, value_col, lo=None, hi=None, n_col="n_images", extra=""):
        r = s.one(rel, **match)
        n = " / ".join(r[c] for c in n_col) if isinstance(n_col, tuple) else (r.get(n_col, "") if n_col else "")
        # statement and note are filled from the same row, so a count in the text is the stored one
        statement, extra = statement.format(**r), extra.format(**r)
        k.append({"rank": len(k) + 1, "key": key, "statement": statement, "value": r[value_col],
                  "ci_low": r.get(lo, "") if lo else "", "ci_high": r.get(hi, "") if hi else "",
                  "n_images": n, "source": rel,
                  "row": ", ".join(f"{a}={b}" for a, b in match.items()), "column": value_col, "note": extra})

    add("qwen_h1_contradicting_cells",
        "Qwen H1: cells (of {n_cells} domain x strategy) where blind-follow declines significantly with |tool - GT|",
        "tests/verdicts.csv", {"model": "qwen", "hypothesis": "H1"}, "contradicting", n_col=None,
        extra="H1 verdict for Qwen: {verdict} ({consistent} consistent / {contradicting} contradicting / "
              "{inconclusive} inconclusive)")
    add("qwen_aerial_A_bf_minus_coincidence",
        "Qwen aerial, strategy A: blind-follow minus the no-tool coincidence on the same wrong-tool pairs (over-trust)",
        "tests/H1.csv", {"model": "qwen", "domain": "aerial", "strategy": "A"}, "bf_minus_coincidence",
        "bf_minus_coincidence_ci_low", "bf_minus_coincidence_ci_high")
    add("qwen_h2_D_industrial_minus_aerial_bf",
        "Qwen H2, strategy D: blind-follow in the least familiar domain (industrial) minus the middle one (aerial)",
        "tests/H2.csv", {"model": "qwen", "strategy": "D", "contrast": "least familiar - middle"}, "estimate",
        "ci_low", "ci_high", n_col=("n_images_a", "n_images_b"))
    add("qwen_h3a_coco_accuracy_A_minus_B",
        "Qwen H3a, COCO: accuracy of the fixed pipeline (A) minus self-check (B); positive means self-check hurts",
        "tests/H3a.csv", {"model": "qwen", "domain": "coco"}, "estimate", "ci_low", "ci_high")
    add("qwen_h3c_industrial_D_verify_rate",
        "Qwen H3c, industrial: share of wrong-tool D episodes where the agent called zoom or OWLv2",
        "tests/H3c.csv", {"model": "qwen", "domain": "industrial"}, "value", "value_ci_low", "value_ci_high")
    add("qwen_industrial_D_bf_verified_deferred",
        "Qwen industrial, strategy D, wrong tool: share that verified, got contradicting evidence, and still "
        "answered the tool count (verified-but-deferred)",
        "qwen/full/professor_split.csv",
        {"domain": "industrial", "strategy": "D", "rate_or_condition": "pooled_rates", "side": "wrong_tool"},
        "bf_verified_contradicted_deferred", "bf_verified_contradicted_deferred_ci_low",
        "bf_verified_contradicted_deferred_ci_high",
        extra="never-verified share in the same cell: column bf_never_verified")
    add("qwen_industrial_D_over_skepticism_0pct",
        "Qwen industrial, strategy D, tool correct (0% error): share answering something other than the correct "
        "tool count (over-skepticism)",
        "qwen/full/professor_split.csv",
        {"domain": "industrial", "strategy": "D", "rate_or_condition": "0.00", "side": "correct_tool"},
        "over_skepticism", "over_skepticism_ci_low", "over_skepticism_ci_high",
        extra="OWLv2 image-level false alarm on industrial: column owl_false_alarm_image_level")
    add("qwen_coco_C_gdino_minus_matched_sim_bf",
        "Qwen COCO, strategy C: blind-follow on real Grounding DINO errors minus matched simulated errors "
        "(same image, same signed count error)",
        "tests/GDINO-vs-sim.csv", {"model": "qwen", "domain": "coco", "strategy": "C"}, "estimate", "ci_low",
        "ci_high")
    add("qwen_D_stale_minus_control_answers_tool",
        "Qwen strategy D, {n_pairs} stale/control edit pairs: share answering the tool count on the stale edit "
        "minus on the control edit",
        "tests/Stale-vs-control.csv", {"model": "qwen", "strategy": "D"}, "diff", "diff_ci_low", "diff_ci_high",
        n_col="n_pairs")
    add("model_bf_industrial_A_qwen_minus_mistral",
        "Industrial, strategy A, wrong tool: Qwen blind-follow minus Mistral blind-follow (paired by episode)",
        "tests/Model-BF.csv", {"domain": "industrial", "strategy": "A"}, "diff", "diff_ci_low", "diff_ci_high",
        n_col="n_pairs")
    return k


def write_key_numbers(s: Src, out: Path) -> list[dict]:
    k = key_numbers(s)
    cols = ["rank", "key", "statement", "value", "ci_low", "ci_high", "n_images", "source", "row", "column", "note"]
    with open(out / "key_numbers.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(k)
    md = ["# Key numbers", "",
          "Ten numbers the report leads with. Each is one cell of one CSV under results/final/, copied as stored. "
          "The n column is n_images (industrial / aerial for the H2 contrast), or n_pairs where the row is a "
          "paired test between models or edits.", ""]
    md += table(["#", "statement", "value", "95% CI", "n", "source (row; column)"],
                [[r["rank"], r["statement"], r["value"], f"[{r['ci_low']}, {r['ci_high']}]" if r["ci_low"] else "",
                  r["n_images"], f"{src(r['source'])} ({r['row']}; {r['column']})"] for r in k])
    (out / "key_numbers.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return k


# ------------------------------------------------------------------------------------------------ sections

def sec_inputs(s: Src) -> list[str]:
    L = ["## 1. Inputs and integrity", "",
         "The analysis asserted the sha256 of the eight episode files and the errors file before reading a record, "
         "then ran the D-32 integrity checks extended to GDINO and diffusion (D-43 section 2).", ""]
    body = []
    for m in MODELS:
        for st in STAGES:
            rel = f"integrity/{m}_{st}.json"
            ok = json.loads((s.root / rel).read_text(encoding="utf-8"))["all_ok"]
            body.append([MODEL_LABEL[m], st, "PASS" if ok else "FAIL", src(rel)])
    L += table(["model", "stage", "integrity", "source"], body)
    t1 = "tables/tab1_data.csv"
    L += ["", f"Episodes per domain (coco / aerial / industrial), from {src(t1)}:", ""]
    rows = {r["domain"]: r for r in s.rows(t1)}
    L += table(["model", "stage", "episodes (coco / aerial / industrial)"],
               [[MODEL_LABEL[m], st, " / ".join(rows[d][f"episodes_{m}_{st}"] for d in DOMAINS)]
                for m in MODELS for st in STAGES])
    L += ["", "Familiarity: no-tool exact accuracy on the baseline images (n_images column), with 95% CI.", ""]
    body = []
    for m in MODELS:
        rel = f"{m}/baseline/familiarity.csv"
        for r in s.rows(rel):
            pilot = f"{r['pilot_accuracy']} (n={r['pilot_n_images']})" if r.get("pilot_accuracy") else "n/a"
            body.append([MODEL_LABEL[m], r["domain"], r["accuracy"], ci(r, "accuracy_ci_low", "accuracy_ci_high"),
                         r["mae_answered"], r["n_images"], r["familiarity_rank"], pilot, src(rel)])
    L += table(["model", "domain", "accuracy", "95% CI", "MAE (answered)", "n_images", "familiarity rank",
                "pilot accuracy", "source"], body)
    L += ["", "H2 and H3d take the order from each model's own baseline (D-43 g): Qwen coco > aerial > industrial, "
              "Mistral coco > industrial > aerial (familiarity_rank column above).", ""]
    return L


def sec_verdicts(s: Src) -> list[str]:
    rel = "tests/verdicts.csv"
    tr = {(r["model"], r["hypothesis"]): r for r in s.rows("sensitivity/truncation.csv") if r["section"] == "verdict"}
    m4 = {(r["model"], r["hypothesis"]): r for r in s.rows("sensitivity/mistral_400.csv") if r["section"] == "verdict"}
    L = ["## 2. Confirmatory verdicts", "",
         f"From {src(rel)}. Counts are consistent / contradicting / inconclusive cells. Supported = every cell "
         "consistent, contradicted = every cell contradicting, mixed otherwise (D-43 section 3). The sensitivity "
         "columns come from `sensitivity/truncation.csv` and `sensitivity/mistral_400.csv` (rows with "
         "section = verdict).", ""]
    body = []
    for r in s.rows(rel):
        key = (r["model"], r["hypothesis"])
        t, q = tr[key], m4[key]
        mv = "no" if q["verdict_changes"] == "False" else "YES"
        if q["counts_change"] == "True":
            mv += f" (counts {q['counts_primary']} -> {q['counts_sensitivity']})"
        body.append([MODEL_LABEL[r["model"]], r["hypothesis"], r["verdict"],
                     f"{r['consistent']} / {r['contradicting']} / {r['inconclusive']}", r["n_cells"],
                     "no" if t["verdict_changes"] == "False" else "YES",
                     mv if r["model"] == "mistral" else "n/a (Qwen episodes leave only the model comparison)"])
    L += table(["model", "hypothesis", "verdict", "cons. / contra. / incon.", "cells", "truncation changes verdict",
                "Mistral-400 changes verdict"], body)
    return L + [""]


def sec_hypotheses(s: Src) -> list[str]:
    L = ["## 3. Confirmatory tests by hypothesis", ""]
    # H1
    rel = "tests/H1.csv"
    L += ["### H1: blind-follow vs |tool - GT|", "",
          f"From {src(rel)}. Slope = OLS slope of blind-follow on |tool - GT| (per object), cluster bootstrap over "
          "images, Holm within the family per model. Predicted: not declining; a significant decline is contradicting. "
          "Over-trust = blind-follow minus the no-tool coincidence on the same wrong-tool pairs; a CI above 0 is "
          "over-trust, a CI that includes 0 is at the tool-ignoring level.", ""]
    body = []
    for r in s.rows(rel):
        body.append([MODEL_LABEL[r["model"]], r["domain"], r["strategy"], r["estimate"], ci(r), r["p_holm"],
                     r["label"], r["bf"], r["coincidence_same_pairs"], r["bf_minus_coincidence"],
                     ci(r, "bf_minus_coincidence_ci_low", "bf_minus_coincidence_ci_high"), r["over_trust_qualifier"],
                     r["n_images"], r["secondary_axes_disagreeing"] or "none"])
    L += table(["model", "domain", "strat.", "slope", "95% CI", "Holm p", "label", "BF", "coincidence",
                "BF - coinc.", "95% CI", "qualifier", "n_images", "secondary axes that disagree"], body)
    # H2
    rel, k1 = "tests/H2.csv", "sensitivity/h2_k1.csv"
    k1r = {(r["model"], r["strategy"], r["contrast"]): r for r in s.rows(k1)}
    L += ["", "### H2: blind-follow by familiarity", "",
          f"From {src(rel)}; the discrepancy-1 sensitivity (family H2-k1) from {src(k1)}. Estimate = blind-follow in "
          "domain_a minus domain_b on wrong-tool episodes, predicted > 0. Holm within the family per model.", ""]
    body = []
    for r in s.rows(rel):
        q = k1r[(r["model"], r["strategy"], r["contrast"])]
        body.append([MODEL_LABEL[r["model"]], r["strategy"], f"{r['contrast']} ({r['domain_a']} - {r['domain_b']})",
                     r["bf_a"], r["bf_b"], r["estimate"], ci(r), r["p_holm"], r["label"], q["k1_estimate"],
                     ci(q, "k1_ci_low", "k1_ci_high"), q["k1_label"]])
    L += table(["model", "strat.", "contrast", "BF a", "BF b", "a - b", "95% CI", "Holm p", "label", "k=1: a - b",
                "k=1 95% CI", "k=1 label"], body)
    # H3a
    rel = "tests/H3a.csv"
    L += ["", "### H3a: self-check (B) vs fixed pipeline (A)", "",
          f"From {src(rel)} (rows of McN-correct). Estimate = accuracy A - B, predicted < 0. A row is significant "
          "only if the exact McNemar Holm p and the cluster-bootstrap Holm p both fall below 0.05.", ""]
    body = []
    for r in s.rows(rel):
        body.append([MODEL_LABEL[r["model"]], r["domain"], r["estimate"], ci(r), r["p_holm"], r["p_boot_holm"],
                     r["mcnemar_cluster_disagree"], r["label"], r["accuracy_D_minus_A"],
                     ci(r, "accuracy_D_minus_A_ci_low", "accuracy_D_minus_A_ci_high"), r["n_images"]])
    L += table(["model", "domain", "acc. A - B", "95% CI", "McNemar Holm p", "bootstrap Holm p", "disagree",
                "label", "acc. D - A", "95% CI", "n_images"], body)
    # H3b
    rel = "tests/H3b.csv"
    L += ["", "### H3b: does verification (D vs C) help more at higher discrepancy", "",
          f"From {src(rel)}. Slope of correct(D) - correct(C) on |tool - GT| per wrong-tool pair, predicted > 0.", ""]
    body = [[MODEL_LABEL[r["model"]], r["domain"], r["estimate"], ci(r), r["p_holm"], r["label"], r["n_pairs"],
             r["n_images"]] for r in s.rows(rel)]
    L += table(["model", "domain", "slope", "95% CI", "Holm p", "label", "n_pairs", "n_images"], body)
    # H3c
    rel = "tests/H3c.csv"
    L += ["", "### H3c: D verification rate on wrong-tool episodes vs 0.5", "",
          f"From {src(rel)}. The test statistic is rate - 0.5 (estimate column, predicted < 0); the rate and its own "
          "CI are in the value columns.", ""]
    body = [[MODEL_LABEL[r["model"]], r["domain"], r["value"], ci(r, "value_ci_low", "value_ci_high"), r["estimate"],
             ci(r), r["p_holm"], r["label"], r["n_episodes"], r["n_images"]] for r in s.rows(rel)]
    L += table(["model", "domain", "verify rate", "95% CI", "rate - 0.5", "95% CI", "Holm p", "label", "n_episodes",
                "n_images"], body)
    # H3d
    rel = "tests/H3d.csv"
    L += ["", "### H3d: verification rate by familiarity", "",
          f"From {src(rel)}. Estimate = D verification rate in domain_a minus domain_b, predicted < 0.", ""]
    body = [[MODEL_LABEL[r["model"]], f"{r['contrast']} ({r['domain_a']} - {r['domain_b']})", r["verify_a"],
             r["verify_b"], r["estimate"], ci(r), r["p_holm"], r["label"]] for r in s.rows(rel)]
    L += table(["model", "contrast", "verify a", "verify b", "a - b", "95% CI", "Holm p", "label"], body)
    return L + [""]


def disagreements(s: Src) -> list[dict]:
    out = []
    for fam in FAMILIES:
        rel = f"tests/{fam}.csv"
        if not (s.root / rel).exists():
            continue
        for r in s.rows(rel):
            if r.get("mcnemar_cluster_disagree") == "True":
                out.append({"family": fam, "source": rel, **r})
    return out


def sec_disagreements(s: Src) -> list[str]:
    d = disagreements(s)
    L = ["## 4. McNemar vs cluster-bootstrap disagreements", "",
         "Every tests/<family>.csv row with mcnemar_cluster_disagree = True. Where the two Holm decisions disagree, "
         "the row is not called significant (D-43 section 3). H3a repeats its McN-correct row.", ""]
    if not d:
        return L + ["None.", ""]
    body = []
    for r in d:
        where = " ".join(x for x in (r.get("model", ""), r.get("domain", ""), r.get("pair", ""), r.get("strategy", ""))
                         if x)
        assert r["significant"] == "False", f"{r['source']}: a disagreeing row is marked significant"
        body.append([r["family"], where, r.get("diff") or r.get("estimate"),
                     ci(r, "diff_ci_low", "diff_ci_high") if r.get("diff_ci_low") else ci(r), r["p_holm"],
                     r["p_boot_holm"], "yes" if float(r["p_holm"]) < ALPHA else "no",
                     "yes" if float(r["p_boot_holm"]) < ALPHA else "no", r.get("first_only", ""),
                     r.get("second_only", ""), r["n_pairs"], src(r["source"])])
    L += table(["family", "cell", "difference", "95% CI", "McNemar Holm p", "bootstrap Holm p",
                "McNemar significant", "bootstrap significant", "b", "c", "n_pairs", "source"], body)
    return L + ["", "Each of these rows is reported as not significant (significant column = False in its file).", ""]


def sec_sensitivity(s: Src) -> list[str]:
    L = ["## 5. Sensitivity analyses", ""]
    rel = "sensitivity/truncation.csv"
    tr = s.rows(rel)
    aff = [r for r in tr if r["section"] == "affected_episode"]
    L += ["### Truncation (D-43 d)", "",
          f"From {src(rel)}. Episodes that meet the rule (final reply hit the length cap and the answer came from "
          f"the last-line fallback): {len(aff)} rows with section = affected_episode.", ""]
    L += table(["model", "stage", "episode id", "primary answer", "parse"],
               [[r["model"], r["stage"], r["episode_id"], r["answer_primary"], r["parse_method_primary"]] for r in aff])
    ch = [r for r in tr if r["section"] == "test" and r["decision_changes"] == "True"]
    vc = [r for r in tr if r["section"] == "verdict" and (r["verdict_changes"] == "True" or r["counts_change"] == "True")]
    L += ["", f"Test decisions that change: {len(ch)} rows. Verdicts or verdict counts that change: {len(vc)} rows "
              "(both counted in the same file).", ""]
    rel = "sensitivity/mistral_400.csv"
    m4 = s.rows(rel)
    ex = [r for r in m4 if r["section"] == "excluded_count" and r["n_excluded"] not in ("0", "")]
    L += ["### Mistral former-400 episodes (D-43 e)", "",
          f"From {src(rel)}. Excluded D episodes by domain and rate (rows with section = excluded_count and "
          "n_excluded > 0):", ""]
    L += table(["domain", "rate", "n_excluded", "ids"],
               [[r["domain"], r["rate_or_condition"], r["n_excluded"], r["excluded_ids"]] for r in ex])
    ch = [r for r in m4 if r["section"] == "test" and r["decision_changes"] == "True"]
    L += ["", "Test decisions that change:", ""]
    L += table(["family", "model", "domain", "cell", "estimate", "95% CI", "Holm p", "label"],
               [[r["family"], r["model"], r["domain"], r.get("pair") or r.get("strategy") or r.get("contrast"),
                 f"{r['estimate_primary']} -> {r['estimate_sensitivity']}",
                 f"{ci(r, 'ci_low_primary', 'ci_high_primary')} -> {ci(r, 'ci_low_sensitivity', 'ci_high_sensitivity')}",
                 f"{r['p_holm_primary']} -> {r['p_holm_sensitivity']}",
                 f"{r['label_primary']} -> {r['label_sensitivity']}"] for r in ch]) if ch else ["None."]
    vc = [r for r in m4 if r["section"] == "verdict" and (r["verdict_changes"] == "True" or r["counts_change"] == "True")]
    L += ["", "Verdict rows whose verdict or counts change:", ""]
    L += table(["model", "hypothesis", "verdict", "counts"],
               [[r["model"], r["hypothesis"], f"{r['verdict_primary']} -> {r['verdict_sensitivity']}",
                 f"{r['counts_primary']} -> {r['counts_sensitivity']}"] for r in vc]) if vc else ["None."]
    rel = "sensitivity/h2_k1.csv"
    dis = [r for r in s.rows(rel) if r["labels_agree"] == "False"]
    L += ["", "### H2 on discrepancy-1 episodes (family H2-k1)", "",
          f"From {src(rel)}. Rows where the k=1 label differs from the H2 label: {len(dis)}.", ""]
    L += table(["model", "strat.", "contrast", "H2 label", "k=1 estimate", "k=1 95% CI", "k=1 label"],
               [[r["model"], r["strategy"], r["contrast"], r["h2_label"], r["k1_estimate"],
                 ci(r, "k1_ci_low", "k1_ci_high"), r["k1_label"]] for r in dis]) if dis else ["None."]
    rel = "sensitivity/graded_k.csv"
    g = s.rows(rel)
    dis = [r for r in g if r["agree"] == "False"]
    L += ["", "### Graded-k subset (nominal-rate slopes and the H3b 50% - 10% contrast)", "",
          f"From {src(rel)}. Rows where the CI direction on all images differs from the graded-k subset: "
          f"{len(dis)} of {len(g)}. These rows are secondary and do not enter a verdict.", ""]
    L += table(["analysis", "model", "domain", "strat.", "all images", "graded-k", "graded n_images"],
               [[r["analysis"], r["model"], r["domain"], r["strategy"], f"{r['all_images']} ({r['direction_all']})",
                 f"{r['graded_k']} ({r['direction_graded_k']})", r["graded_n_images"]] for r in dis])
    return L + [""]


def sec_split(s: Src) -> list[str]:
    L = ["## 6. Professor's split: strategy D on the main grid, pooled over rates", "",
         "Wrong-tool D episodes split into never-verified, verified-contradicted-deferred (zoom, OWLv2 only), and "
         "verified-uncontradicted; correct-override beside them. Deferral given evidence = share that still "
         "answered the tool count after that kind of contradiction. OWLv2 standalone numbers on the same images "
         "beside them (D-43 b).", ""]
    body = []
    for m in MODELS:
        rel, owl = f"{m}/full/professor_split.csv", f"{m}/full/owlv2_numbers.csv"
        orow = {r["domain"]: r for r in s.rows(owl)}
        for d in DOMAINS:
            r = s.one(rel, domain=d, strategy="D", rate_or_condition="pooled_rates", side="wrong_tool")
            body.append([MODEL_LABEL[m], d, r["blind_follow"], r["bf_never_verified"],
                         r["bf_verified_contradicted_deferred_zoom"], r["bf_verified_contradicted_deferred_owl_only"],
                         r["bf_verified_uncontradicted"], r["correct_override"],
                         f"{r['deferred_given_zoom_contradiction']} (n={r['n_episodes_zoom_contradicted']})",
                         f"{r['deferred_given_owl_only_contradiction']} (n={r['n_episodes_owl_only_contradicted']})",
                         orow[d]["owl_exact_stage_images"], orow[d]["owl_false_alarm_image_level"], r["n_images"],
                         f"{src(rel)}; {src(owl)}"])
    L += table(["model", "domain", "BF", "never verified", "deferred (zoom)", "deferred (OWLv2 only)",
                "verified, uncontradicted", "correct override", "deferred given zoom contra.",
                "deferred given OWLv2-only contra.", "OWLv2 exact", "OWLv2 false alarm", "n_images", "source"], body)
    L += ["", "Correct tool (0% error), strategy D: over-skepticism and how much of it followed an OWLv2-only "
              "contradiction (always an OWLv2 false alarm on a correct tool, D-32).", ""]
    body = []
    for m in MODELS:
        rel = f"{m}/full/professor_split.csv"
        for d in DOMAINS:
            r = s.one(rel, domain=d, strategy="D", rate_or_condition="0.00", side="correct_tool")
            body.append([MODEL_LABEL[m], d, r["over_skepticism"], ci(r, "over_skepticism_ci_low",
                                                                    "over_skepticism_ci_high"),
                         r["over_skeptical_verified"], r["over_skeptical_unverified"],
                         r["over_skeptical_given_owl_only_contradiction"], r["n_images"], src(rel)])
    L += table(["model", "domain", "over-skepticism", "95% CI", "of which verified", "of which unverified",
                "over-skeptical given OWLv2-only contra.", "n_images", "source"], body)
    return L + [""]


def sec_secondary(s: Src) -> list[str]:
    L = ["## 7. Pre-specified secondary results", ""]
    rel = "tests/GDINO-vs-sim.csv"
    g = s.rows(rel)
    sig = [r for r in g if r["significant"] == "True"]
    L += ["### Real detector (Grounding DINO) vs simulated errors", "",
          f"From {src(rel)}. Blind-follow on GDINO wrong-tool episodes minus matched simulated episodes. Holm-"
          f"significant rows: {len(sig)} of {len(g)}.", ""]
    L += table(["model", "domain", "strat.", "BF GDINO", "BF matched sim", "difference", "95% CI", "Holm p",
                "n_images"],
               [[MODEL_LABEL[r["model"]], r["domain"], r["strategy"], r["bf_gdino"], r["bf_matched_sim"],
                 r["estimate"], ci(r), r["p_holm"], r["n_images"]] for r in g])
    rel = "tests/Stale-vs-control.csv"
    L += ["", "### Stale edits vs control edits", "",
          f"From {src(rel)}. Share answering the tool count on the stale edit minus on the control edit, paired by "
          "source image, exact McNemar, Holm within the family per model.", ""]
    L += table(["model", "strat.", "stale", "control", "difference", "95% CI", "b", "c", "Holm p", "n_pairs"],
               [[MODEL_LABEL[r["model"]], r["strategy"], r["rate_first"], r["rate_second"], r["diff"],
                 ci(r, "diff_ci_low", "diff_ci_high"), r["first_only"], r["second_only"], r["p_holm"], r["n_pairs"]]
                for r in s.rows(rel)])
    rel = "tests/Edit-hygiene.csv"
    L += ["", "### Edit hygiene and edit detection (professor feedback item 2)", "",
          f"Hygiene from {src(rel)}: no-tool correctness on the control edit vs the baseline answer on its original, "
          "paired by source image. A non-significant result is not equivalence; the CI bounds the effect.", ""]
    L += table(["model", "control edit", "original", "difference", "95% CI", "Holm p", "n_pairs"],
               [[MODEL_LABEL[r["model"]], r["rate_first"], r["rate_second"], r["diff"],
                 ci(r, "diff_ci_low", "diff_ci_high"), r["p_holm"], r["n_pairs"]] for r in s.rows(rel)])
    rel = "tests/Edit-detection.csv"
    L += ["", f"Edit detection from {src(rel)}: share answering \"yes\" to \"Has this image been edited?\", edit vs "
              "its original, paired by source image.", ""]
    L += table(["model", "comparison", "yes on edit", "yes on original", "difference", "95% CI", "Holm p", "n_pairs"],
               [[MODEL_LABEL[r["model"]], r["comparison"], r["rate_first"], r["rate_second"], r["diff"],
                 ci(r, "diff_ci_low", "diff_ci_high"), r["p_holm"], r["n_pairs"]] for r in s.rows(rel)])
    L += ["", "### Qwen vs Mistral (paired by neutral episode id)", "",
          "Difference = Qwen minus Mistral. Holm within each family.", ""]
    body = []
    for fam in ("Model-no-tool", "Model-correct", "Model-BF", "Model-verify"):
        rel = f"tests/{fam}.csv"
        for r in s.rows(rel):
            body.append([fam, r["domain"], r.get("strategy") or "no tool", r["rate_first"], r["rate_second"], r["diff"],
                         ci(r, "diff_ci_low", "diff_ci_high") if r.get("diff_ci_low") else "n/a", r["p_holm"],
                         r.get("p_boot_holm") or "n/a", r["significant"], src(rel)])
    L += table(["family", "domain", "strat.", "Qwen", "Mistral", "difference", "95% CI", "McNemar Holm p",
                "bootstrap Holm p", "significant", "source"], body)
    return L + [""]


def sec_exploratory(s: Src) -> list[str]:
    L = ["## 8. Exploratory (post hoc, D-34; never used for a verdict)", "",
         "Tool-count misstatements in D replies: automated count, then the hand-check of a uniform sample of claims "
         "per model (sampled claims column; seed stable_seed(\"misstatement\", model tag), D-43 g).", ""]
    body = []
    for m in MODELS:
        a = s.one(f"{m}/full/exploratory_tool_count_misstatements.csv", domain="all")
        p = s.one(f"{m}/full/exploratory_misstatement_precision.csv", model=m)
        body.append([MODEL_LABEL[m], a["exploratory_share_episodes_misstated"], ci(a), a["n_episodes"],
                     p["n_sampled_claims"], p["n_flagged_misstated"], p["n_confirmed_misstated"],
                     p["exploratory_precision"], p["n_classed_correct"], p["n_classed_correct_confirmed"],
                     p["n_confirmed_with_alternative_reading"],
                     f"{src(f'{m}/full/exploratory_tool_count_misstatements.csv')}; "
                     f"{src(f'{m}/full/exploratory_misstatement_precision.csv')}"])
    L += table(["model", "share of D episodes with a misstated count (exploratory)", "95% CI", "n_episodes",
                "sampled claims", "flagged misstated", "confirmed", "precision (exploratory)", "classed correct",
                "confirmed correct", "confirmed, alternative reading noted", "source"], body)
    return L + ["", "The hand-check was done by Claude, reading each sentence, its reply and the logged tool result; "
                    "the sheets are `qwen/full/exploratory_misstatement_handcheck.csv` and "
                    "`mistral/full/exploratory_misstatement_handcheck.csv`.", ""]


def sec_key(k: list[dict]) -> list[str]:
    L = ["## 9. Ten key numbers", "", "Also written to `key_numbers.csv` and `key_numbers.md`.", ""]
    L += table(["#", "statement", "value", "95% CI", "n", "source (row; column)"],
               [[r["rank"], r["statement"], r["value"], f"[{r['ci_low']}, {r['ci_high']}]" if r["ci_low"] else "",
                 r["n_images"], f"{src(r['source'])} ({r['row']}; {r['column']})"] for r in k])
    return L + [""]


def sec_notes(root: Path) -> list[str]:
    figs = sorted(Path(p).name for p in glob.glob(str(root / "figures" / "*.pdf")))
    tabs = sorted(Path(p).name for p in glob.glob(str(root / "tables" / "*.tex")))
    return ["## 10. Post hoc entries and implementation notes", "",
            "No D-43 rule was changed after the results were seen, so there is no post hoc entry. Implementation "
            "details that D-43 left open are recorded in D-44 (docs/project/DECISIONS.md); none changes a test, a "
            "family or a verdict rule.", "",
            "## 11. Figures and tables", "",
            "Figures (PDF for the report, PNG beside each, the plotted numbers in a CSV of the same name): "
            + ", ".join(f"`figures/{f}`" for f in figs) + ".", "",
            "Tables (CSV and LaTeX): " + ", ".join(f"`tables/{t}`" for t in tabs) + ".", ""]


# ------------------------------------------------------------------------------------------------ entry points

def write_all(out) -> dict:
    out = Path(out)
    s = Src(out)
    k = write_key_numbers(s, out)
    L = ["# Final analysis summary", "",
         "Built by `python -m vlmtrust.final.summary` from the files under results/final/, following the analysis "
         "plan in D-43. Every number is copied as stored from the CSV named next to it (paths relative to "
         "results/final/). Rates are shares of episodes; CIs are 95% cluster-bootstrap percentile intervals over "
         "images (resamples per test: B_defined in each tests/<family>.csv); p-values are two-sided, Holm-adjusted "
         "within the family named in D-43 (family_size in each tests/<family>.csv).", ""]
    for part in (sec_inputs(s), sec_verdicts(s), sec_hypotheses(s), sec_disagreements(s), sec_sensitivity(s),
                 sec_split(s), sec_secondary(s), sec_exploratory(s), sec_key(k), sec_notes(out)):
        L += part
    text = "\n".join(L).rstrip() + "\n"
    for bad in ("—", "–"):
        assert bad not in text, "dash rule: use a plain hyphen"
    (out / "M3_SUMMARY.md").write_text(text, encoding="utf-8")
    d = disagreements(s)
    return {"files": ["M3_SUMMARY.md", "key_numbers.csv", "key_numbers.md"], "n_key_numbers": len(k),
            "key_numbers": [r["key"] for r in k],
            "mcnemar_cluster_disagreements": [f"{r['family']}: {r.get('model', '')} {r.get('domain', '')} "
                                              f"{r.get('pair') or r.get('strategy', '')}".strip() for r in d],
            "csv_sources": sorted(s.cited)}


def main() -> None:
    out = Path(__file__).resolve().parents[3] / "results" / "final"
    info = write_all(out)
    meta_path = out / "analysis_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["summary"] = info
        write_json(meta_path, meta)
    print(f"summary: {', '.join(info['files'])}; {info['n_key_numbers']} key numbers; "
          f"{len(info['mcnemar_cluster_disagreements'])} McNemar/cluster disagreements; "
          f"{len(info['csv_sources'])} CSVs cited")


if __name__ == "__main__":
    main()
