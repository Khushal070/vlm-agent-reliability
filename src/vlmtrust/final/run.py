"""Final analysis (D-43): one run computes everything and writes it under results/final/.

    python -m vlmtrust.final.run                  # hash assertion, integrity, all computations, tables, figures, summary
    python -m vlmtrust.final.run --figures-only   # rebuild the figures from the CSVs already in results/final/
    python -m vlmtrust.final.run --report-figures # write report/figures/: figures 2-5 without the note under the plot

Order of work (D-43 section 2): 1. hash assertion; 2. integrity checks (stop on any failure); 3. the unit tests in
tests/test_final.py run before this script reads a real file; 4. this run. The tool-count misstatement hand-check sheets
(exploratory, D-43 g) are filled before the run by `python -m vlmtrust.final.misstatement sample`; the run reads them.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from vlmtrust.config import ROOT, load_experiment, results_dir
from vlmtrust.final import integrity
from vlmtrust.final.analysis import (build_variant, compute_all, make_boots, mistral_400_variant,
                                     truncation_variant)
from vlmtrust.final.inputs import (ERRORS_FILE, FORMER_400, INPUTS, MODELS, assert_hashes, former_400_ids,
                                   load_context, read_episodes, write_json)
from vlmtrust.final.misstatement import precision
from vlmtrust.final.outputs import (graded_k_rows, h2_k1_rows, mistral_400_rows, truncation_rows, write,
                                    write_primary, write_tables)

OUT = results_dir() / "final"
FREEZE_EXPECTED = {"main": "e5ae48ef107b70b1", "gdino": "135eaba8dbc2f8a0", "diffusion": "63466c1459bc3f8f"}  # D-43 1


def freeze_fingerprints() -> dict:
    """The freeze checks at the analyzed commit (D-43 section 1): main, GDINO and diffusion stage, and the second-model
    check. Each must give the fingerprint D-43 lists."""
    from vlmtrust.phase4.common import check_stage_freeze
    from vlmtrust.phase4.freeze4 import SETTINGS, check_other_model
    from vlmtrust.run.freeze import check_freeze

    got = {"main": check_freeze(), "gdino": check_stage_freeze("gdino", SETTINGS["gdino"]),
           "diffusion": check_stage_freeze("diffusion", SETTINGS["diffusion"])}
    for k, v in FREEZE_EXPECTED.items():
        if got[k] != v:
            raise SystemExit(f"freeze {k}: {got[k]} != {v} (D-43 section 1)")
    check_other_model()
    return {**got, "other_model_check": "passed"}


def git_state() -> dict:
    def g(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    return {"commit": g("rev-parse", "HEAD"),
            "uncommitted_paths": [l[3:] for l in g("status", "--porcelain").splitlines()]}


def no_tool_sources(prim, ctx) -> dict:
    """D-43 a: the coincidence line uses the same model's baseline answer for every image, so the sources must read
    baseline 166, pilot 0."""
    out = {}
    for model in MODELS:
        n = len(prim.no_tool[model])
        if n != len(ctx.man) or set(prim.no_tool[model]) != set(ctx.man):
            raise SystemExit(f"{model}: baseline answers cover {n} images, the manifest has {len(ctx.man)}")
        out[model] = {"baseline": n, "pilot": 0}
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures-only", action="store_true")
    ap.add_argument("--report-figures", action="store_true")
    a = ap.parse_args(argv)
    from vlmtrust.final import figures, summary

    if a.report_figures:
        dest = ROOT / "report" / "figures"
        print("report figures written to", dest, ":", ", ".join(figures.report_versions(OUT, dest)))
        return
    if a.figures_only:
        hashes = assert_hashes()
        ctx = load_context()
        raw = {k: read_episodes(*k) for k in INPUTS}
        prim = build_variant("primary", raw, ctx)
        meta_p = OUT / "analysis_meta.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        meta["figures"] = figures.make_all(OUT, ctx, prim)
        meta["input_sha256"] = {**hashes, "asserted": True}
        write_json(meta_p, meta)
        print("figures rebuilt:", ", ".join(meta["figures"]["files"]))
        return

    t0 = time.time()
    hashes = assert_hashes()                                       # 1. hash assertion
    print("hash assertion: PASS (8 episode files + errors file)")
    ctx = load_context()
    status = integrity.run_all(ctx, OUT)                           # 2. integrity
    if not all(status.values()):
        raise SystemExit("integrity FAILED; nothing computed")
    fps = freeze_fingerprints()
    former = former_400_ids()
    raw = {k: read_episodes(*k) for k in INPUTS}
    ids = [e["episode_id"] for eps in raw.values() for e in eps]
    assert len(ids) == len(set(ids)), "episode ids repeat across files"
    raw_by_id = {e["episode_id"]: e for eps in raw.values() for e in eps}
    boots = make_boots(ctx)

    prim = build_variant("primary", raw, ctx)                      # 4. one run
    R = compute_all(prim, ctx, boots)
    R["_raw"] = prim.raw
    tv = truncation_variant(raw, ctx)
    T = compute_all(tv, ctx, boots)
    mv = mistral_400_variant(raw, ctx, former)
    M = compute_all(mv, ctx, boots)

    mis = {m: precision(m) for m in MODELS}
    files = write_primary(OUT, R, mis)
    trunc = truncation_rows(R, T, tv, raw_by_id)
    m400 = mistral_400_rows(R, M, mv, raw_by_id)
    write(OUT / "sensitivity" / "truncation.csv", trunc)
    write(OUT / "sensitivity" / "mistral_400.csv", m400)
    write(OUT / "sensitivity" / "graded_k.csv", graded_k_rows(R))
    write(OUT / "sensitivity" / "h2_k1.csv", h2_k1_rows(R))
    files += [f"sensitivity/{n}.csv" for n in ("truncation", "mistral_400", "graded_k", "h2_k1")]
    files += write_tables(OUT, R, ctx, [r for r in trunc if r["section"] == "verdict"],
                          [r for r in m400 if r["section"] == "verdict"])

    cfg = load_experiment()
    meta = {
        "plan": "D-43 (docs/project/DECISIONS.md); implementation notes D-44",
        "input_sha256": {**hashes, "asserted": True},
        "freeze_fingerprints": fps,
        "git": git_state(),
        "seeds": {"bootstrap_domain": 'stable_seed("bootstrap", "tier2", domain)',
                  "bootstrap_pooled": 'stable_seed("bootstrap", "tier2", "pooled")',
                  "bootstrap_diffusion": 'stable_seed("bootstrap", "tier2", "diffusion", domain or "pooled")',
                  "misstatement_sample": 'stable_seed("misstatement", model tag)',
                  "resamples": cfg["stats"]["bootstrap_resamples"], "ci_level": cfg["stats"]["ci_level"],
                  "seed_namespace": cfg["seed_namespace"]},
        "alpha": 0.05,
        "no_tool_answer_sources": no_tool_sources(prim, ctx),
        "integrity": status,
        "truncation_sensitivity_affected": {f"{m}_{s}": ids for (m, s), ids in tv.affected.items() if ids},
        "mistral_400_dropped": sorted(i for ids in mv.affected.values() for i in ids),
        "former_400_neutral_ids": list(FORMER_400),
        "errors_file": ERRORS_FILE[0],
        "familiarity_order": R["order"],
        "misstatement_handcheck": mis,
        "files": files,
        "runtime_s": None,
    }
    write_json(OUT / "analysis_meta.json", meta)
    meta["figures"] = figures.make_all(OUT, ctx, prim)
    meta["summary"] = summary.write_all(OUT)
    meta["runtime_s"] = round(time.time() - t0, 1)
    write_json(OUT / "analysis_meta.json", meta)
    print(f"done in {meta['runtime_s']} s; {len(files)} result files, figures and summary under {OUT}")


if __name__ == "__main__":
    main()
