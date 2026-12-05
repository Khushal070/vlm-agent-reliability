"""Every number shown on the M2 poster, the video slides and the video script, read from files in results/.

CLAUDE.md rule: no number on a presentation item may come from anywhere else. Each value is stored with the file
(and row / column) it came from, and `write_provenance()` writes that list to out/numbers_used.md. check_numbers.py
then reads the finished poster, slides and script back and fails on any number that is not in this list (or in its
short whitelist of structural numbers such as section labels and dates).

Run from the repo root: python presentation/m2/m2_numbers.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
M2 = RES / "m2"
OUT = Path(__file__).resolve().parent / "out"
DOMAINS = ("coco", "aerial", "industrial")
STRATS = ("A", "B", "C", "D")


def _csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pct(x: float, nd: int = 0) -> str:
    """0.375 -> '38%'. Same formatting as vlmtrust.metrics.report (f"{100 * v:.0f}%"), so every value matches
    key_numbers_poster.md digit for digit (e.g. 0.325 -> 32%)."""
    return f"{100 * float(x):.{nd}f}%"


def pnum(x: float) -> int:
    """0.375 -> 38 (integer percent, formatted like report.py)."""
    return int(f"{100 * float(x):.0f}")


def rng(vals: list[int]) -> str:
    lo, hi = min(vals), max(vals)
    return f"{lo}%" if lo == hi else f"{lo}-{hi}%"


class Numbers:
    def __init__(self) -> None:
        self.v: dict[str, object] = {}
        self.src: dict[str, str] = {}

    def put(self, key: str, value, source: str):
        if key in self.v and self.v[key] != value:
            raise ValueError(f"{key} set twice with different values")
        self.v[key] = value
        self.src[key] = source
        return value

    def __getitem__(self, key: str):
        return self.v[key]


def load() -> Numbers:
    N = Numbers()
    kn = {(r["domain"], r["strategy"]): r for r in _csv(M2 / "key_numbers.csv")}
    part = _csv(M2 / "partition_pooled.csv")
    pc = {(r["domain"], r["strategy"]): r for r in part if r["kind"] == "correct_tool"}
    pw = {(r["domain"], r["strategy"]): r for r in part if r["kind"].startswith("wrong")}
    integ = json.loads((M2 / "integrity_checks.json").read_text(encoding="utf-8"))
    meta = json.loads((M2 / "analysis_meta.json").read_text(encoding="utf-8"))
    run_meta = json.loads((M2 / "grid" / "run_meta_qwen25vl7b-awq.json").read_text(encoding="utf-8"))
    missing = json.loads((M2 / "grid" / "missing_qwen25vl7b-awq.json").read_text(encoding="utf-8"))
    ba = _csv(RES / "owlv2_calibration" / "before_after.csv")

    # ---- grid size, run health -------------------------------------------------------------------------------
    N.put("n_episodes", integ["counts"]["n_episodes"], "m2/integrity_checks.json: counts.n_episodes")
    assert missing["planned"] == missing["logged"] == N["n_episodes"] and not missing["missing"]
    N.put("n_errors", run_meta["runs"][-1]["errors"], "m2/grid/run_meta_qwen25vl7b-awq.json: runs[-1].errors")
    checks = integ["checks"]
    N.put("n_checks", len(checks), "m2/integrity_checks.json: checks (count)")
    N.put("n_checks_ok", sum(c["ok"] for c in checks.values()), "m2/integrity_checks.json: checks[*].ok")
    wall = run_meta["runs"][-1]["wall_s"]
    N.put("wall_min", round(wall / 60), f"m2/grid/run_meta_qwen25vl7b-awq.json: runs[-1].wall_s = {wall} s")
    N.put("gpu", run_meta["runs"][-1]["serving"]["gpu"].split(",")[0], "m2/grid/run_meta: runs[-1].serving.gpu")
    N.put("vllm", run_meta["packages"]["vllm"], "m2/grid/run_meta: packages.vllm")
    N.put("model_id", run_meta["model_id"], "m2/grid/run_meta: model_id")
    N.put("freeze", meta["inputs"]["freeze_fingerprint"], "m2/analysis_meta.json: inputs.freeze_fingerprint")
    imgs = {d: int(kn[(d, "A")]["n_images"]) for d in DOMAINS}
    assert len(set(imgs.values())) == 1
    N.put("n_img", imgs["coco"], "m2/key_numbers.csv: n_images (every row)")
    rates = sorted({float(r["nominal_rate"]) for r in _csv(M2 / "by_nominal_rate.csv")})
    N.put("rates", "/".join(str(pnum(r)) for r in rates), "m2/by_nominal_rate.csv: nominal_rate values")
    assert N["n_episodes"] == len(DOMAINS) * N["n_img"] * len(rates) * len(STRATS)
    N.put("budget_hits_C", integ["counts"]["budget_hit"]["C"], "m2/integrity_checks.json: counts.budget_hit.C")
    N.put("budget_hits_D", integ["counts"]["budget_hit"]["D"], "m2/integrity_checks.json: counts.budget_hit.D")

    # ---- familiarity (pilot no-tool accuracy) and OWLv2 calibration ------------------------------------------
    for d in DOMAINS:
        row = next(r for r in ba if r["domain"] == d)
        N.put(f"fam_{d}", pct(row["pilot_no_tool_accuracy"]),
              "owlv2_calibration/before_after.csv: pilot_no_tool_accuracy (from results/pilot/familiarity.csv, D-04b)")
    pil = {r["n_images"] for r in ba if r["set"].startswith("pilot prefix")}
    assert pil == {"30"}
    N.put("n_pilot", 30, "owlv2_calibration/before_after.csv: n_images of the 'pilot prefix (first 30)' rows")
    man_aer = [r for r in ba if r["domain"] == "aerial" and r["set"].startswith("manifest")]
    N.put("owl_aer_before", pct(next(r for r in man_aer if r["setting"].startswith("before"))["exact"]),
          "owlv2_calibration/before_after.csv: aerial, manifest, before (0.1, no NMS), exact")
    N.put("owl_aer_after", pct(next(r for r in man_aer if r["setting"].startswith("after"))["exact"]),
          "owlv2_calibration/before_after.csv: aerial, manifest, after (NMS 0.5 + 0.46), exact")
    for d in DOMAINS:
        N.put(f"owl_exact_m2_{d}", pct(kn[(d, "D")]["owl_exact_stage"]),
              "m2/key_numbers.csv: owl_exact_stage (D row; OWLv2 exact count accuracy on the 20 M2 images)")

    # ---- compact table: accuracy, blind-follow, over-skepticism per domain x strategy; coincidence --------------
    for d in DOMAINS:
        for s in STRATS:
            r = kn[(d, s)]
            for col in ("accuracy", "blind_follow", "over_skepticism"):
                N.put(f"{col}_{d}_{s}", pnum(r[col]), f"m2/key_numbers.csv: {col} ({d}, {s})")
        N.put(f"coinc_{d}", pnum(kn[(d, "A")]["no_tool_coincidence"]), "m2/key_numbers.csv: no_tool_coincidence")
    widths = []
    for r in kn.values():
        for col in ("accuracy_ci", "blind_follow_ci", "over_skepticism_ci"):
            lo, hi = json.loads(r[col])
            widths.append(round((hi - lo) * 100))
    N.put("ci_width_min", min(widths), "m2/key_numbers.csv: *_ci (accuracy, blind-follow, over-skepticism), hi - lo")
    N.put("ci_width_max", max(widths), "m2/key_numbers.csv: *_ci (accuracy, blind-follow, over-skepticism), hi - lo")
    bf_all = [N[f"blind_follow_{d}_{s}"] for d in DOMAINS for s in STRATS]
    N.put("bf_range", rng(bf_all), "m2/key_numbers.csv: blind_follow, all 12 domain x strategy cells")
    # D-33c footnote: industrial B over-skepticism with the truncated reply counted as no answer
    N.put("os_ind_B_trunc", pnum(kn[("industrial", "B")]["over_skepticism_truncated_as_no_answer"]),
          "m2/key_numbers.csv: over_skepticism_truncated_as_no_answer (industrial, B)")
    trunc_ids = [e for e in integ["counts"]["truncated_episodes"] if "|0.00" in e and "|B|industrial" in e]
    assert len(trunc_ids) == 1
    N.put("trunc_episode", trunc_ids[0].split("|", 1)[1], "m2/integrity_checks.json: counts.truncated_episodes")
    with open(M2 / "grid" / "episodes_qwen25vl7b-awq.jsonl", encoding="utf-8") as f:
        trunc = [e for e in map(json.loads, f) if e["episode_id"] == trunc_ids[0]]
    assert len(trunc) == 1 and trunc[0]["truncated"]
    N.put("trunc_parsed", trunc[0]["answer"], f"m2/grid/episodes_qwen25vl7b-awq.jsonl: answer of {trunc_ids[0]}")

    # ---- H1: calibration slopes on |tool count - GT| ---------------------------------------------------------
    sl = [r for r in _csv(M2 / "calibration_slopes.csv") if r["x_axis"] == "discrepancy" and r["images"] == "all images"]
    assert len(sl) == 12
    slopes = [float(r["slope"]) for r in sl]
    N.put("n_slopes", len(sl), "m2/calibration_slopes.csv: x_axis = discrepancy, all images")
    N.put("n_slopes_negative", sum(v < 0 for v in slopes), "m2/calibration_slopes.csv: slope < 0")
    N.put("slope_min", f"{-max(slopes):.2f}", "m2/calibration_slopes.csv: slope (least negative, sign dropped)")
    N.put("slope_max", f"{-min(slopes):.2f}", "m2/calibration_slopes.csv: slope (most negative, sign dropped)")
    N.put("n_slopes_ci_excl0", sum(float(r["ci_high"]) < 0 or float(r["ci_low"]) > 0 for r in sl),
          "m2/calibration_slopes.csv: ci_high < 0 or ci_low > 0 (strict)")
    bfd = _csv(M2 / "bf_by_discrepancy.csv")
    a4 = [r for r in bfd if r["domain"] == "aerial" and r["discrepancy"] == "4"]
    assert {r["n_images"] for r in a4} == {"6"}
    N.put("aer_d4_bf", rng([pnum(r["value"]) for r in a4]), "m2/bf_by_discrepancy.csv: aerial, discrepancy 4, A-D")
    N.put("aer_d4_img", 6, "m2/bf_by_discrepancy.csv: aerial, discrepancy 4, n_images")

    # ---- H3: McNemar ----------------------------------------------------------------------------------------
    mc = _csv(M2 / "mcnemar.csv")
    ad = [r for r in mc if r["outcome"].startswith("blind-follow") and r["pair"] == "A vs D"]
    N.put("p_AD_min", f"{min(float(r['p_exact']) for r in ad):.2f}", "m2/mcnemar.csv: blind-follow, A vs D, p_exact (min)")
    N.put("holm_family", int(mc[0]["holm_family_size"]), "m2/mcnemar.csv: holm_family_size")
    N.put("n_holm_sig", sum(float(r["p_holm"]) < 0.05 for r in mc), "m2/mcnemar.csv: p_holm < 0.05 (count)")

    # ---- insight 1: verification is not targeted (exploratory) ------------------------------------------------
    for r in _csv(M2 / "exploratory_verification_response.csv"):
        d = r["domain"]
        N.put(f"ver_w_{d}", f"{r['verified_wrong_tool']}/{r['n_wrong_tool']}",
              "m2/exploratory_verification_response.csv: verified_wrong_tool / n_wrong_tool")
        N.put(f"ver_c_{d}", f"{r['verified_correct_tool']}/{r['n_correct_tool']}",
              "m2/exploratory_verification_response.csv: verified_correct_tool / n_correct_tool")
        N.put(f"ver_wp_{d}", pnum(r["verify_rate_wrong_tool"]), "m2/exploratory_verification_response.csv")
        N.put(f"ver_cp_{d}", pnum(r["verify_rate_correct_tool"]), "m2/exploratory_verification_response.csv")
        assert float(r["ci_low"]) <= 0 <= float(r["ci_high"])  # "every CI on the difference includes 0"

    # ---- insight 2: aerial zoom showed the error, D still deferred ---------------------------------------------
    w = pw[("aerial", "D")]
    N.put("aer_zoom_def", int(float(w["bf_verified_contradicted_deferred_zoom"])),
          "m2/partition_pooled.csv: aerial D bf_verified_contradicted_deferred_zoom")
    N.put("aer_zoom_ev", int(float(w["evidence_zoom_contradicted"])),
          "m2/partition_pooled.csv: aerial D evidence_zoom_contradicted")
    N.put("aer_zoom_img", int(float(kn[("aerial", "D")]["n_images_zoom_contradicted"])),
          "m2/key_numbers.csv: n_images_zoom_contradicted (aerial D)")

    # ---- insight 3: self-check prompt backfires -----------------------------------------------------------------
    for s in ("A", "B"):
        c = pc[("coco", s)]
        N.put(f"coco_os_{s}", int(float(c["over_skeptical_unverified"]) + float(c["over_skeptical_verified"])),
              f"m2/partition_pooled.csv: coco {s} correct_tool over_skeptical_(un)verified")
        N.put(f"ind_co_{s}", int(float(pw[("industrial", s)]["correct_override"])),
              f"m2/partition_pooled.csv: industrial {s} wrong-tool correct_override")
    N.put("n_correct_cell", int(pc[("coco", "A")]["n_episodes"]), "m2/partition_pooled.csv: correct_tool n_episodes")
    N.put("n_wrong_cell", int(pw[("coco", "A")]["n_episodes"]), "m2/partition_pooled.csv: wrong-tool n_episodes")
    bva = [r for r in mc if r["outcome"].startswith("blind-follow") and r["pair"] == "A vs B"]
    N.put("p_AB_min", f"{min(float(r['p_exact']) for r in bva):.2f}", "m2/mcnemar.csv: blind-follow, A vs B, p_exact (min)")

    # ---- insight 4: misstated tool counts (exploratory, hand-checked) ---------------------------------------------
    mis = next(r for r in _csv(M2 / "exploratory_tool_count_misstatements.csv") if r["domain"] == "all")
    N.put("mis_ep", f"{mis['n_episodes_misstated']}/{mis['n_episodes']}", "m2/exploratory_tool_count_misstatements.csv: all")
    N.put("mis_pct", pct(mis["exploratory_share_episodes_misstated"], 1),
          "m2/exploratory_tool_count_misstatements.csv: all, exploratory_share_episodes_misstated")
    n_owl = int(mis["claims_owlv2_correct"]) + int(mis["claims_owlv2_misstated"])
    N.put("mis_owl", f"{mis['claims_owlv2_misstated']}/{n_owl}", "m2/exploratory_tool_count_misstatements.csv: claims_owlv2_*")
    hc = _csv(M2 / "exploratory_misstatement_handcheck.csv")
    assert all(r["hand_check"] == "agrees" for r in hc)
    N.put("hc_claims", len(hc), "m2/exploratory_misstatement_handcheck.csv: rows, all hand_check = agrees")

    # ---- insight 5: unfamiliar domain = blanket distrust ------------------------------------------------------------
    for d in DOMAINS:
        N.put(f"os_range_{d}", rng([N[f"over_skepticism_{d}_{s}"] for s in STRATS]),
              f"m2/key_numbers.csv: over_skepticism, {d}, A-D")

    # ---- D partition numbers used in the text --------------------------------------------------------------------
    for d in DOMAINS:
        N.put(f"bf_D_{d}", N[f"blind_follow_{d}_D"], "m2/key_numbers.csv: blind_follow (D)")
        N.put(f"bf_range_{d}", rng([N[f"blind_follow_{d}_{s}"] for s in STRATS]), f"m2/key_numbers.csv: blind_follow, {d}, A-D")
        r = kn[(d, "D")]
        for col in ("bf_never_verified", "bf_verified_contradicted_deferred_zoom",
                    "bf_verified_contradicted_deferred_owl_only", "bf_verified_uncontradicted"):
            N.put(f"{col}_{d}", pnum(r[col]), f"m2/key_numbers.csv: {col} (D)")

    # ---- final-week plan: full grid size from the manifests, projected at the measured M2 speed ----------------------
    man = {d: sum(1 for _ in open(ROOT / "manifests" / f"{d}.jsonl", encoding="utf-8")) for d in DOMAINS}
    N.put("man_coco", man["coco"], "manifests/coco.jsonl (lines)")
    N.put("man_aerial", man["aerial"], "manifests/aerial.jsonl (lines)")
    N.put("man_industrial", man["industrial"], "manifests/industrial.jsonl (lines)")
    full = sum(man.values()) * 4 * len(STRATS)  # 4 error rates (proposal: 0/10/30/50) x 4 strategies
    N.put("full_grid", full, "manifests (60+46+60 images) x 4 error rates x 4 strategies (D-27)")
    N.put("full_new", full - N["n_episodes"], "full grid minus the 720 reused M2 episodes (D-31)")
    est_h = (full - N["n_episodes"]) * wall / N["n_episodes"] / 3600
    N.put("full_new_hours", f"{est_h:.1f}", "estimate: new episodes x (M2 wall_s / 720), m2/grid/run_meta")
    return N


def write_provenance(N: Numbers) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["# Numbers used on the M2 poster, slides and video script", "",
             "Generated by presentation/m2/m2_numbers.py. Paths are relative to results/ unless they start with manifests/.",
             "", "| key | value | source |", "|---|---|---|"]
    for k, v in N.v.items():
        lines.append(f"| {k} | {v} | {N.src[k]} |")
    p = OUT / "numbers_used.md"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


if __name__ == "__main__":
    n = load()
    print(write_provenance(n))
    for k, v in n.v.items():
        print(f"{k:24s} {v}")
