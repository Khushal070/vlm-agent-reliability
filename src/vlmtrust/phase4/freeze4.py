"""Stage freezes for the added conditions (D-38). The main freeze (configs/frozen_m2.json) stays untouched.

    python -m vlmtrust.phase4.freeze4 --stage gdino --write       # laptop, after building GDINO tool outputs
    python -m vlmtrust.phase4.freeze4 --stage gdino --check       # Colab, before the stage runs
    python -m vlmtrust.phase4.freeze4 --stage diffusion --write   # laptop, after the hand-check (apply + build-tools)
    python -m vlmtrust.phase4.freeze4 --stage diffusion --check
    python -m vlmtrust.phase4.freeze4 --check-other-model         # second model: every non-model main-freeze setting unchanged

Each stage fingerprint covers the current main fingerprint (so check_freeze must pass first) plus everything the stage
adds: GDINO serve rule and tool outputs; diffusion generation settings, plan, hand-check decisions, kept-edit manifests
(with pixel hashes), their tool outputs, the served OWLv2 on the kept edits, and the edit-detection prompts and code.
"""
from __future__ import annotations

import argparse
import json

from vlmtrust.config import load_experiment, results_dir
from vlmtrust.data.build_manifest import load_manifest
from vlmtrust.phase4.common import PROMPT4_DIR, check_stage_freeze, write_stage_freeze
from vlmtrust.run.freeze import FREEZE_PATH, ROOT, canon_sha, check_freeze, diff, episode_settings, text_sha

DOMAINS = ("coco", "aerial", "industrial")


def gdino_settings() -> dict:
    main_fp = check_freeze()
    cfg = load_experiment()
    return {
        "main_freeze": main_fp,
        "gdino": cfg["detectors"]["gdino"],
        "condition": cfg["phase4"]["gdino_condition"],
        "n_images": {d: len(load_manifest(d)) for d in DOMAINS},
        "tool_outputs": {d: text_sha(results_dir() / "tool_outputs_gdino" / f"{d}.jsonl") for d in DOMAINS},
        "builder_code": text_sha(ROOT / "src/vlmtrust/phase4/gdino_tool.py"),
    }


def diffusion_settings() -> dict:
    from vlmtrust.detectors.owl import owl_serve_params, serve_owlv2
    from vlmtrust.detectors.run_cache import load_cache
    from vlmtrust.phase4 import diffusion as df

    main_fp = check_freeze()
    cfg = load_experiment()
    owl = {}
    for d in DOMAINS:
        thr, nms = owl_serve_params(cfg, d)
        cache = load_cache("owlv2_edits", d)
        owl[d] = canon_sha({e["image_id"]: serve_owlv2(cache[e["image_id"]], thr, nms) for e in df.load_edits(d)})
    return {
        "main_freeze": main_fp,
        "generation": cfg["phase4"]["diffusion"],
        "plan": text_sha(df.PLAN_PATH),
        "decisions": text_sha(df.decisions_path()),
        "edits": {d: text_sha(df.edits_manifest_path(d)) for d in DOMAINS},
        "tool_outputs": {d: text_sha(df.tool_outputs_path(d)) for d in DOMAINS},
        "owl_served_on_edits": owl,
        "edit_detection": {"question": cfg["phase4"]["edit_detection"]["question"],
                           "prompts": {p.name: text_sha(p) for p in sorted(PROMPT4_DIR.glob("*edit_detection*"))
                                       + sorted(PROMPT4_DIR.glob("*yes_no*"))},
                           "code": text_sha(ROOT / "src/vlmtrust/phase4/edit_detect.py")},
    }


SETTINGS = {"gdino": gdino_settings, "diffusion": diffusion_settings}


def check_other_model() -> list[str]:
    """For the second model: every main-freeze setting except the model and its serving must equal the frozen one, so the API
    model sees the same prompts, manifests, tool outputs, OWLv2 outputs, decoding and agent rules as Qwen (D-40)."""
    frozen = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))["settings"]
    now = episode_settings()
    skip = ("model", "serving")
    changed = diff({k: v for k, v in frozen.items() if k not in skip}, {k: v for k, v in now.items() if k not in skip})
    if changed:
        raise SystemExit(f"Second model: settings changed since the M2 freeze: {', '.join(changed)}. Refusing (D-40).")
    return sorted(k for k in now if k not in skip)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=sorted(SETTINGS))
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    g.add_argument("--show", action="store_true")
    g.add_argument("--check-other-model", action="store_true")
    a = ap.parse_args()
    if a.check_other_model:
        print(f"second model: non-model settings match the M2 freeze ({', '.join(check_other_model())})")
        return
    if not a.stage:
        ap.error("--stage is required")
    fn = SETTINGS[a.stage]
    if a.write:
        rec = write_stage_freeze(a.stage, fn())
        print(f"{a.stage}: frozen {rec['fingerprint']} (main freeze {rec['settings']['main_freeze']})")
    elif a.check:
        print(f"{a.stage}: settings match the stage freeze: {check_stage_freeze(a.stage, fn)}")
    else:
        s = fn()
        print(json.dumps(s, indent=1, sort_keys=True))
        print(canon_sha(s)[:16])


if __name__ == "__main__":
    main()
