"""Config freeze for the main-grid subset and every stage that reuses or extends it (D-31).

    python -m vlmtrust.run.freeze --show      # print the settings and the fingerprint they give now
    python -m vlmtrust.run.freeze --write     # freeze: write configs/frozen_m2.json (laptop, once, after calibration)
    python -m vlmtrust.run.freeze --check     # exit 1 if anything that affects episodes changed

The fingerprint is sha256 over a canonical JSON of every setting that can change an episode: model + pinned revision,
engine + version, serving parameters (incl. max_model_len), decoding, image bounds, budget, stop sequence, strategy
definitions, every prompt file, manifests, the main-grid subset image ids, the corrupted tool outputs, swap labels, OWLv2 (model,
vocabulary, query template, NMS, frozen thresholds and a hash of the exact served output for every manifest image),
GDINO settings, and the source of the files that run an episode. Text files are hashed with LF line endings, so the
laptop (Windows checkout, CRLF) and Colab (LF) give the same fingerprint.
The runner refuses the frozen stages (grid, full, baseline) for the Qwen model if the fingerprint differs from
configs/frozen_m2.json, and prints which settings changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from vlmtrust.config import CONFIG_DIR, MANIFEST_DIR, ROOT, load_experiment, load_models, results_dir

FREEZE_PATH = CONFIG_DIR / "frozen_m2.json"
FROZEN_STAGES = ("grid", "full", "baseline")
DOMAINS = ("coco", "aerial", "industrial")
# files whose code decides what an episode is (prompt assembly, agent loop, actions, tools, served OWLv2, request
# fields, answer parsing). Added conditions must not edit them, or the main-grid subset episodes would have to be re-run.
EPISODE_CODE = ("src/vlmtrust/agent/answer.py", "src/vlmtrust/agent/backend.py", "src/vlmtrust/agent/episode.py",
                "src/vlmtrust/agent/graph.py", "src/vlmtrust/agent/json_action.py", "src/vlmtrust/agent/strategies.py",
                "src/vlmtrust/tools/toolbox.py", "src/vlmtrust/detectors/owl.py", "src/vlmtrust/geometry.py")


def text_sha(path: Path) -> str:
    """sha256 of a text file with LF line endings (CRLF in a Windows checkout gives the same hash)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def canon_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def episode_settings() -> dict:
    from vlmtrust.agent.graph import STOP
    from vlmtrust.agent.strategies import STRATEGIES, budget_message
    from vlmtrust.data.build_manifest import load_manifest
    from vlmtrust.detectors.owl import owl_serve_params, serve_owlv2
    from vlmtrust.detectors.run_cache import domain_vocabulary, load_cache

    cfg, models = load_experiment(), load_models()
    m = models["qwen"]
    rdir = results_dir()
    swaps = json.loads((rdir / "swap_labels.json").read_text(encoding="utf-8"))
    owl: dict = {"model": cfg["detectors"]["owlv2"]["model"], "query_template": "a photo of a {class}",
                 "nms_iou": cfg["detectors"]["owlv2"]["nms_iou"], "domains": {}}
    for d in DOMAINS:
        thr, nms = owl_serve_params(cfg, d)
        cache = load_cache("owlv2", d)
        served = {r["image_id"]: serve_owlv2(cache[r["image_id"]], thr, nms) for r in load_manifest(d)}
        owl["domains"][d] = {"threshold": thr, "vocabulary": domain_vocabulary(d, cfg), "served_sha": canon_sha(served)}
    return {
        "model": {k: m[k] for k in ("model_id", "revision", "tag", "engine", "engine_version")},
        "serving": {"max_model_len": m["max_model_len"], **m["vllm"]},
        "decoding_and_agent": cfg["agent"],
        "image": cfg["image"],
        "stop_sequences": STOP,
        "budget_message": budget_message(cfg["agent"]["max_agent_tool_calls"]),
        "strategies": STRATEGIES,
        "prompts": {p.name: text_sha(p) for p in sorted((CONFIG_DIR / "prompts").glob("*"))},
        "grid": {k: cfg[k] for k in ("seed_namespace", "error_rates", "m2_error_rates", "images_per_domain",
                                     "m2_images_per_domain", "strategies", "targets_per_image", "min_target_box_area")},
        "manifests": {d: text_sha(MANIFEST_DIR / f"{d}.jsonl") for d in DOMAINS},
        "m2_image_ids": {d: [r["image_id"] for r in load_manifest(d)[: cfg["m2_images_per_domain"]]] for d in DOMAINS},
        "tool_outputs": {d: text_sha(rdir / "tool_outputs" / f"{d}.jsonl") for d in DOMAINS},
        "swap_labels": {d: {t: v["label"] for t, v in swaps[d].items()} for d in DOMAINS},
        "owlv2": owl,
        "gdino": cfg["detectors"]["gdino"],
        "corruption": {k: cfg[k] for k in ("error_types", "confidence_bands", "conf_pool_min_size", "swap_label",
                                           "matching")},
        "episode_code": {f: text_sha(ROOT / f) for f in EPISODE_CODE},
    }


def fingerprint(settings: dict) -> str:
    return canon_sha(settings)[:16]


def diff(old: dict, new: dict, prefix: str = "") -> list[str]:
    """Dotted paths of settings that differ."""
    out = []
    for k in sorted(set(old) | set(new)):
        a, b = old.get(k), new.get(k)
        if isinstance(a, dict) and isinstance(b, dict):
            out += diff(a, b, f"{prefix}{k}.")
        elif a != b:
            out.append(f"{prefix}{k}")
    return out


def write_freeze() -> dict:
    s = episode_settings()
    rec = {"fingerprint": fingerprint(s), "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "settings": s}
    FREEZE_PATH.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return rec


def check_freeze(engine: str | None = None, engine_version: str | None = None) -> str:
    """Raise SystemExit unless the current settings give the frozen fingerprint (and the live server matches)."""
    if not FREEZE_PATH.exists():
        raise SystemExit("The episode config is not frozen yet (configs/frozen_m2.json missing, D-31). The grid, full and "
                         "baseline stages only run on the frozen config.")
    frozen = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    now = episode_settings()
    fp = fingerprint(now)
    if fp != frozen["fingerprint"]:
        changed = diff(frozen["settings"], now)
        raise SystemExit(f"Episode config changed since the M2 freeze (frozen {frozen['fingerprint']}, now {fp}). "
                         f"Changed: {', '.join(changed) or 'unknown'}. Refusing to run: M2 episodes are reused in the "
                         f"full grid, so nothing that affects episodes may change (D-31).")
    want = frozen["settings"]["model"]
    for k, v in (("engine", engine), ("engine_version", engine_version)):
        if v is not None and str(v) != str(want[k]):
            raise SystemExit(f"The server runs {k} {v!r}, the frozen config says {want[k]!r} (D-31). Refusing to run.")
    return fp


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--show", action="store_true")
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.write:
        rec = write_freeze()
        print(f"frozen: {rec['fingerprint']} -> {FREEZE_PATH}")
    elif a.check:
        print(f"config matches the freeze: {check_freeze()}")
    else:
        s = episode_settings()
        print(json.dumps(s, indent=1, sort_keys=True))
        print(f"fingerprint: {fingerprint(s)}")


if __name__ == "__main__":
    main()
