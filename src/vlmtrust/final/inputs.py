"""Inputs of the final analysis (D-43 section 1): the eight episode files with their pinned sha256, the errors file of
the Mistral main grid, tool outputs, manifests and served OWLv2 lists, and the stage adapters that let the committed
classifier (vlmtrust.metrics.metrics.classify) read the GDINO and diffusion episodes.

Why an adapter: the committed cell_kind() treats an episode with rate None as a no-tool episode. GDINO and diffusion
agent episodes have rate None by design (D-39, D-41), so they are classified on a copy whose rate field holds the
condition name ("gdino", "stale_edit", "control_edit"). Nothing else changes: wrong_tool, tool_count, events and the
tool output's provenance come from the logged record and the committed tool-output files. Diffusion episodes are
clustered by source image (D-43 section 3), so the attached copy carries image_id = the source image and keeps the edit
id in edit_id.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from vlmtrust.config import load_experiment, results_dir
from vlmtrust.data.build_manifest import load_manifest
from vlmtrust.metrics.metrics import attach, classify
from vlmtrust.run.episode_log import read_jsonl

DOMAINS = ("coco", "aerial", "industrial")
STRATEGIES = ("A", "B", "C", "D")
MODELS = {"qwen": "qwen25vl7b-awq", "mistral": "mistral-small-3.2"}
MODEL_NAME = {"qwen": "Qwen2.5-VL-7B (AWQ)", "mistral": "Mistral Small 3.2 24B"}
STAGES = ("full", "baseline", "gdino", "diffusion")

# D-43 section 1: path under results/, sha256 of the raw bytes, number of episodes
INPUTS: dict[tuple[str, str], tuple[str, str, int]] = {
    ("qwen", "full"): ("full/episodes_qwen25vl7b-awq.jsonl",
                       "09819ab21cb3c5c5bcc8ce291876aa9e3c3b8caf3c30dea9af2a71f446083797", 2656),
    ("qwen", "baseline"): ("baseline/episodes_qwen25vl7b-awq.jsonl",
                           "144ef149d89f6c53296d58fc36b5807498d02a349205bd5cdb0ec13dde692c7e", 166),
    ("qwen", "gdino"): ("gdino/episodes_qwen25vl7b-awq.jsonl",
                        "14fb2b748906ea1800e6ec56b212edbbc42f54f3c5c962261515f2cdd0f0b841", 664),
    ("qwen", "diffusion"): ("diffusion/episodes_qwen25vl7b-awq.jsonl",
                            "a9587de22d9dee83857eed3c3ab99789a51df364557bae6718968d049f24edb0", 688),
    ("mistral", "full"): ("openrouter/full/episodes_mistral-small-3.2.jsonl",
                          "1a3cc784872889ae185595eadc6588fa78068178559e1b7e889acd4361c0c24b", 2656),
    ("mistral", "baseline"): ("openrouter/baseline/episodes_mistral-small-3.2.jsonl",
                              "4cbbba072aafad2134f91e04fa06add97219ee0e199fd03d374566fd6eba56c5", 166),
    ("mistral", "gdino"): ("openrouter/gdino/episodes_mistral-small-3.2.jsonl",
                           "51293c6558986cc124f7202e50b1c7f36c9240823c1f7ac13442672c3c0c3c28", 664),
    ("mistral", "diffusion"): ("openrouter/diffusion/episodes_mistral-small-3.2.jsonl",
                               "c4abca178814569c067ed9152260e431590af7008321f05694551b691de0531d", 688),
}
ERRORS_FILE = ("openrouter/full/episodes_mistral-small-3.2_errors.jsonl",
               "afe0177289abb57b5b3f79b7d275be9e1d8e5a3871bce157e126c29449e917e2", 20)
# D-42: the 8 main-grid ids whose first attempt got HTTP 400 (neutral ids, without the model tag)
FORMER_400 = ("D|industrial-train-140|0.00", "D|industrial-train-140|0.10", "D|industrial-test-30|0.50",
              "D|industrial-valid-38|0.10", "D|industrial-train-29|0.30", "D|industrial-train-111|0.50",
              "D|industrial-train-133|0.50", "D|aerial-train-221|0.30")
IMAGE_CAP_FLAG = "provider_image_cap"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_hashes(root: Optional[Path] = None) -> dict[str, str]:
    """D-43 guard: every input file must have its pinned sha256 before a record is read. Stops on any mismatch."""
    root = root or results_dir()
    got = {}
    for rel, sha, _ in list(INPUTS.values()) + [ERRORS_FILE]:
        h = sha256_file(root / rel)
        if h != sha:
            raise SystemExit(f"sha256 mismatch for results/{rel}: {h} != pinned {sha} (D-43 section 1). Stopping.")
        got[rel] = h
    return got


def neutral_id(episode_id: str) -> str:
    """strategy | image | rate or condition: the episode id without the model tag (D-43 f)."""
    return episode_id.split("|", 1)[1]


def former_400_ids(root: Optional[Path] = None) -> list[str]:
    """Neutral ids of the main-grid episodes whose first attempt failed with HTTP 400, read from the errors file."""
    rel = ERRORS_FILE[0]
    rows = read_jsonl((root or results_dir()) / rel)
    ids = sorted({neutral_id(r["episode_id"]) for r in rows if "Error code: 400" in r.get("error", "")})
    if sorted(ids) != sorted(FORMER_400):
        raise SystemExit(f"former-400 ids in {rel} differ from D-42: {ids}")
    return ids


@dataclass
class Context:
    """Everything the analysis reads besides the episodes."""
    cfg: dict
    man: dict[str, dict]                     # image_id -> manifest record (all domains)
    man_by_domain: dict[str, list[dict]]
    edits: dict[str, dict]                   # edit id -> kept-edit record
    tos_main: dict[str, dict]                # domain -> {(image_id, rate): simulated tool output}
    tos_gdino: dict[str, dict]               # domain -> {image_id: GDINO tool output}
    tos_edit: dict[str, dict]                # domain -> {edit id: edit tool output}
    owl_main: dict[str, list[dict]] = field(default_factory=dict)   # image_id -> served OWLv2 list
    owl_edit: dict[str, list[dict]] = field(default_factory=dict)   # edit id -> served OWLv2 list (owlv2_edits)


def load_context() -> Context:
    from vlmtrust.detectors.owl import owl_serve_params, serve_owlv2
    from vlmtrust.detectors.run_cache import load_cache
    from vlmtrust.phase4 import diffusion as df
    from vlmtrust.phase4.gdino_tool import load_gdino_outputs
    from vlmtrust.tools.build_tool_outputs import load_tool_outputs

    cfg = load_experiment()
    mbd = {d: load_manifest(d) for d in DOMAINS}
    man = {r["image_id"]: r for d in DOMAINS for r in mbd[d]}
    edits = {e["image_id"]: e for d in DOMAINS for e in df.load_edits(d)}
    ctx = Context(cfg=cfg, man=man, man_by_domain=mbd, edits=edits,
                  tos_main={d: load_tool_outputs(d) for d in DOMAINS},
                  tos_gdino={d: load_gdino_outputs(d) for d in DOMAINS},
                  tos_edit={d: df.load_edit_tool_outputs(d) for d in DOMAINS})
    for d in DOMAINS:
        thr, nms = owl_serve_params(cfg, d)
        cache = load_cache("owlv2", d)
        for r in mbd[d]:
            ctx.owl_main[r["image_id"]] = serve_owlv2(cache[r["image_id"]], thr, nms)
        cache_e = load_cache("owlv2_edits", d)
        for eid, e in edits.items():
            if e["domain"] == d:
                ctx.owl_edit[eid] = serve_owlv2(cache_e[eid], thr, nms)
    return ctx


def read_episodes(model: str, stage: str, root: Optional[Path] = None) -> list[dict]:
    rel, _, n = INPUTS[(model, stage)]
    eps = read_jsonl((root or results_dir()) / rel)
    if len(eps) != n:
        raise SystemExit(f"results/{rel}: {len(eps)} records, D-43 lists {n}")
    return eps


def condition_of(ep: dict) -> str:
    """'simulated' (main grid), 'no_tool', 'gdino', 'stale_edit', 'control_edit', 'edit_detection'."""
    if ep.get("strategy") == "edit_detect":
        return "edit_detection"
    if ep.get("condition"):
        return ep["condition"] if ep["strategy"] != "no_tool" or ep["condition"] in ("stale_edit", "control_edit") \
            else "no_tool"
    return "no_tool" if ep["strategy"] == "no_tool" else "simulated"


def attach_stage(eps: list[dict], stage: str, ctx: Context) -> list[dict]:
    """Copies of the episodes with the committed classification under "outcome" (edit detection is left out: it has
    no counting outcome). Every copy carries "condition" and "cluster" (the bootstrap sampling unit)."""
    if stage in ("full", "baseline"):
        out = attach(eps, ctx.tos_main if stage == "full" else {}, ctx.man)
        for e in out:
            e["condition"] = "simulated" if stage == "full" else "no_tool"
            e["cluster"] = e["image_id"]
        return out
    out = []
    for ep in eps:
        if ep["strategy"] == "edit_detect":
            continue
        if stage == "gdino":
            to = ctx.tos_gdino[ep["domain"]][ep["image_id"]]
            tb = ctx.man[ep["image_id"]]["target_boxes"]
            a = dict(ep, rate="gdino")
            e = dict(ep, condition="gdino")
        elif stage == "diffusion":
            ed = ctx.edits[ep["image_id"]]
            cond = "stale_edit" if ed["edit_type"] == "stale" else "control_edit"
            to = ctx.tos_edit[ep["domain"]][ep["image_id"]] if ep["strategy"] != "no_tool" else None
            tb = ed["target_boxes"]
            a = dict(ep, rate=cond) if ep["strategy"] != "no_tool" else dict(ep)
            e = dict(ep, condition=cond, edit_id=ep["image_id"], image_id=ed["source_image_id"],
                     edit_type=ed["edit_type"])
        else:
            raise ValueError(stage)
        e["outcome"] = classify(a, to, tb)
        e["cluster"] = e["image_id"]
        out.append(e)
    return out


def edit_detection_episodes(eps: list[dict]) -> list[dict]:
    out = []
    for ep in eps:
        if ep["strategy"] == "edit_detect":
            e = dict(ep)
            e["cluster"] = ep["source_image_id"]
            out.append(e)
    return out


def tool_output_for(e: dict, ctx: Context) -> Optional[dict]:
    """The primary tool output an attached episode was shown (None for no-tool)."""
    if e["strategy"] == "no_tool":
        return None
    if e["condition"] == "simulated":
        return ctx.tos_main[e["domain"]][(e["image_id"], round(e["rate"], 4))]
    if e["condition"] == "gdino":
        return ctx.tos_gdino[e["domain"]][e["image_id"]]
    return ctx.tos_edit[e["domain"]][e["edit_id"]]


def record_for(e: dict, ctx: Context) -> dict:
    """Manifest record (main, baseline, GDINO) or kept-edit record (diffusion) of an attached episode."""
    return ctx.edits[e["edit_id"]] if e.get("edit_id") else ctx.man[e["image_id"]]


def write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, default=str) + "\n", encoding="utf-8")
