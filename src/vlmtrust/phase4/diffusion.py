"""Diffusion stale-tool edits and background controls (prof feedback item 2; D-36c-e, D-41).

Laptop (CPU):
    python -m vlmtrust.phase4.diffusion plan        # manifests/diffusion/edit_plan.jsonl + plan_report.json
    python -m vlmtrust.phase4.diffusion apply       # hand-check decisions -> manifests/diffusion/edits_<domain>.jsonl
Colab (GPU, no vLLM server running):
    python -m vlmtrust.phase4.diffusion generate    # 3 candidates per (image, edit type); resumable
    python -m vlmtrust.phase4.diffusion owl         # OWLv2 cache on every candidate (strategy D's second detector)
    python -m vlmtrust.phase4.diffusion sheet       # results/diffusion_edits/handcheck_sheet.html (self-contained)
Both (deterministic, CPU):
    python -m vlmtrust.phase4.diffusion build-tools # tool output of each kept edit = the source image's 0% output
Colab, after the hand-check:
    python -m vlmtrust.phase4.diffusion bundle-kept # kept edit PNGs -> results/send_back_p4_kept_edits.zip (second-model runs)

Edit types:
  stale   = one target removed by SD inpainting. The tool still reports the source image's 0%-error output, so its box
            for the removed object now points at background: tool count = n, GT = n - 1.
  control = a region of the same size that touches no annotated object is inpainted. The tool output is unchanged and
            still correct (GT = n).
Plan (fixed before any generation, seeded, D-03): image eligible if some target's mask (box grown by mask_margin_px)
overlaps no other target box and a same-size control box exists that overlaps no annotated box grown by the margin.
The removed target is drawn uniformly among the eligible targets; the control box uniformly among all valid positions.
The first images_per_domain eligible images per domain in manifest order are used.
Generation: an SD window around the mask (side >= max(sd_side, context_factor x the mask's longer side), clipped to
the image), resized so its longer side is sd_side (sides multiple of 8), inpainted, resized back, and pasted into the
original only inside the mask, so every pixel outside the mask is the original pixel.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw

from vlmtrust.config import MANIFEST_DIR, load_experiment, results_dir, stable_seed
from vlmtrust.data.build_manifest import image_path, load_manifest, pixel_sha256
from vlmtrust.run.episode_log import read_jsonl

DOMAINS = ("coco", "aerial", "industrial")
EDIT_TYPES = ("stale", "control")
PLAN_DIR = MANIFEST_DIR / "diffusion"
PLAN_PATH = PLAN_DIR / "edit_plan.jsonl"
PLAN_REPORT = PLAN_DIR / "plan_report.json"


def edits_manifest_path(domain: str) -> Path:
    return PLAN_DIR / f"edits_{domain}.jsonl"


def ddir() -> Path:
    """Generation outputs. Not results/diffusion/: that is the episode stage's folder, which --archive-stale may move."""
    p = results_dir() / "diffusion_edits"
    p.mkdir(parents=True, exist_ok=True)
    return p


def candidates_log() -> Path:
    return ddir() / "candidates.jsonl"


def cand_file(domain: str, cand_id: str) -> str:
    """Path of a candidate image relative to results_dir()."""
    return f"diffusion_edits/images/{domain}/{cand_id}.png"


# ---------------------------------------------------------------- geometry (pure)

def grow(b: list, m: int, W: int, H: int) -> list[int]:
    return [max(0, b[0] - m), max(0, b[1] - m), min(W, b[2] + m), min(H, b[3] + m)]


def overlaps(a: list, b: list) -> bool:
    """Pixel-set overlap of [x1, y1, x2, y2) boxes (touching edges do not overlap)."""
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def occupancy(W: int, H: int, boxes: list[list[int]]) -> np.ndarray:
    occ = np.zeros((H, W), dtype=np.int32)
    for b in boxes:
        occ[max(0, b[1]):min(H, b[3]), max(0, b[0]):min(W, b[2])] = 1
    return occ


def integral(occ: np.ndarray) -> np.ndarray:
    H, W = occ.shape
    S = np.zeros((H + 1, W + 1), dtype=np.int64)
    S[1:, 1:] = occ.cumsum(0).cumsum(1)
    return S


def valid_positions(occ: np.ndarray, w: int, h: int, S: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
    """Top-left (ys, xs) of every w x h box with no occupied pixel, row-major order. S: integral(occ), if precomputed."""
    H, W = occ.shape
    if w > W or h > H or w <= 0 or h <= 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    if S is None:
        S = integral(occ)
    win = S[h:, w:] - S[:-h, w:] - S[h:, :-w] + S[:-h, :-w]  # shape (H-h+1, W-w+1)
    ys, xs = np.nonzero(win == 0)
    return ys, xs


def round8(v: float) -> int:
    return max(64, 8 * int(v / 8 + 0.5))


def sd_window(mask: list[int], W: int, H: int, sd_side: int, context: float) -> dict:
    mw, mh = mask[2] - mask[0], mask[3] - mask[1]
    side = max(sd_side, int(np.ceil(context * max(mw, mh))))
    ww, wh = min(W, side), min(H, side)
    cx, cy = (mask[0] + mask[2]) / 2, (mask[1] + mask[3]) / 2
    x0 = int(round(min(max(0.0, cx - ww / 2), W - ww)))
    y0 = int(round(min(max(0.0, cy - wh / 2), H - wh)))
    win = [x0, y0, x0 + ww, y0 + wh]
    assert win[0] <= mask[0] and win[1] <= mask[1] and win[2] >= mask[2] and win[3] >= mask[3], (mask, win)
    scale = sd_side / max(ww, wh)
    return {"window": win, "sd_size": [round8(ww * scale), round8(wh * scale)]}


# ---------------------------------------------------------------- plan (laptop)

def plan_image(rec: dict, dcfg: dict) -> tuple[Optional[dict], str]:
    W, H, m = rec["width"], rec["height"], dcfg["mask_margin_px"]
    tb = rec["target_boxes"]
    if len(tb) < dcfg["min_targets_source"]:
        return None, "too_few_targets"
    allb = tb + [o["box"] for o in rec.get("other_objects", [])]
    occ = occupancy(W, H, [grow(b, m, W, H) for b in allb])
    S = integral(occ)
    removable, eligible = 0, []
    for i, b in enumerate(tb):
        M = grow(b, m, W, H)
        if any(overlaps(M, tb[j]) for j in range(len(tb)) if j != i):
            continue
        removable += 1
        ys, xs = valid_positions(occ, M[2] - M[0], M[3] - M[1], S)
        if len(ys):
            eligible.append((i, M, ys, xs))
    if not eligible:
        return None, "no_control_region" if removable else "every_target_touches_another"
    i, M, ys, xs = random.Random(stable_seed(rec["image_id"], "diffusion", "remove")).choice(eligible)
    k = random.Random(stable_seed(rec["image_id"], "diffusion", "control")).randrange(len(ys))
    w, h = M[2] - M[0], M[3] - M[1]
    C = [int(xs[k]), int(ys[k]), int(xs[k]) + w, int(ys[k]) + h]
    return {"remove_index": i, "stale_mask": M, "control_mask": C, "n_eligible_targets": len(eligible),
            "n_control_positions": int(len(ys))}, "eligible"


def build_plan(cfg: dict) -> tuple[list[dict], dict]:
    dcfg = cfg["phase4"]["diffusion"]
    rows, report = [], {"settings": dcfg, "domains": {}}
    for d in DOMAINS:
        recs = load_manifest(d)
        reasons, chosen = Counter(), []
        for r in recs:
            p, why = plan_image(r, dcfg)
            reasons[why] += 1
            if p and len(chosen) < dcfg["images_per_domain"]:
                chosen.append((r, p))
        for r, p in chosen:
            for et in EDIT_TYPES:
                mask = p["stale_mask"] if et == "stale" else p["control_mask"]
                win = sd_window(mask, r["width"], r["height"], dcfg["sd_side"], dcfg["context_factor"])
                gt = r["gt_count"] - (1 if et == "stale" else 0)
                rows.append({
                    "plan_id": f"{r['image_id']}~{et}", "domain": d, "source_image_id": r["image_id"],
                    "manifest_rank": r["rank"], "edit_type": et, "mask_box": mask,
                    "removed_gt_index": p["remove_index"] if et == "stale" else None,
                    "removed_box": r["target_boxes"][p["remove_index"]] if et == "stale" else None,
                    **win, "gt_source": r["gt_count"], "gt_edited": gt,
                    "negative_prompt": dcfg["negative_prompt"].replace("{plural}", plural_of(r, cfg)),
                    "candidates": [{"cand_id": f"{r['image_id']}~{et}~c{c}", "index": c,
                                    "seed": stable_seed(r["image_id"], et, c, "diffusion")}
                                   for c in range(dcfg["candidates_per_edit"])],
                })
        report["domains"][d] = {
            "n_manifest_images": len(recs), "n_eligible": reasons["eligible"], "ineligible": {k: v for k, v in reasons.items() if k != "eligible"},
            "n_selected": len(chosen), "selected": [r["image_id"] for r, _ in chosen],
            "source_gt_counts": dict(sorted(Counter(r["gt_count"] for r, _ in chosen).items())),
            "edited_gt_1": sum(1 for r, _ in chosen if r["gt_count"] - 1 == 1),
            "in_m2_prefix": sum(1 for r, _ in chosen if r["rank"] < cfg["m2_images_per_domain"]),
        }
    report["n_plan_rows"] = len(rows)
    report["n_candidates"] = sum(len(x["candidates"]) for x in rows)
    return rows, report


def plural_of(rec: dict, cfg: dict) -> str:
    """The plural used in the question ("How many {plural} are in this image?", D-06)."""
    q = rec["question"]
    return q[len("How many "): q.index(" are in this image")]


def write_plan() -> dict:
    rows, report = build_plan(load_experiment())
    PLAN_DIR.mkdir(parents=True, exist_ok=True)
    with open(PLAN_PATH, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    PLAN_REPORT.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


def load_plan() -> list[dict]:
    return read_jsonl(PLAN_PATH)


# ---------------------------------------------------------------- generation (Colab GPU)

def mask_image(size: tuple[int, int], box: list[int], offset: tuple[int, int] = (0, 0)) -> Image.Image:
    m = Image.new("L", size, 0)
    ImageDraw.Draw(m).rectangle([box[0] - offset[0], box[1] - offset[1], box[2] - offset[0] - 1, box[3] - offset[1] - 1],
                                fill=255)
    return m


def paste_inside(original: Image.Image, generated_window: Image.Image, window: list[int], mask: list[int]) -> Image.Image:
    """Original image with the pixels inside `mask` taken from the generated window; all other pixels unchanged."""
    out = original.copy()
    region = generated_window.crop((mask[0] - window[0], mask[1] - window[1], mask[2] - window[0], mask[3] - window[1]))
    out.paste(region, (mask[0], mask[1]))
    return out


def inpaint_one(pipe, src: Image.Image, spec: dict, cand: dict, dcfg: dict, device: str) -> tuple[Image.Image, bool]:
    import torch

    win, (sw, sh) = spec["window"], spec["sd_size"]
    ww, wh = win[2] - win[0], win[3] - win[1]
    w_img = src.crop(win).resize((sw, sh), Image.BICUBIC)
    w_mask = mask_image((ww, wh), spec["mask_box"], (win[0], win[1])).resize((sw, sh), Image.NEAREST)
    gen = torch.Generator(device=device).manual_seed(cand["seed"])
    res = pipe(prompt=dcfg["prompt"], negative_prompt=spec["negative_prompt"], image=w_img, mask_image=w_mask,
               height=sh, width=sw, num_inference_steps=dcfg["steps"], guidance_scale=dcfg["guidance_scale"],
               strength=dcfg["strength"], generator=gen)
    out = res.images[0].convert("RGB").resize((ww, wh), Image.BICUBIC)
    nsfw = bool(res.nsfw_content_detected[0]) if getattr(res, "nsfw_content_detected", None) else False
    return paste_inside(src, out, win, spec["mask_box"]), nsfw


def _versions() -> dict:
    import importlib.metadata as md

    out = {}
    for p in ("diffusers", "torch", "transformers", "accelerate", "safetensors", "pillow"):
        try:
            out[p] = md.version(p)
        except Exception:
            out[p] = None
    return out


def generate(domains: list[str], limit: Optional[int] = None) -> None:
    import torch
    from diffusers import StableDiffusionInpaintPipeline

    from vlmtrust.serve.common import gpu_name

    import diffusers

    cfg = load_experiment()
    dcfg = cfg["phase4"]["diffusion"]
    if diffusers.__version__ != dcfg["diffusers_version"]:
        raise SystemExit(f"diffusers {diffusers.__version__} installed, the config pins {dcfg['diffusers_version']} "
                         f"(defaults and scheduler depend on it). pip install -r requirements-diffusion.txt")
    plan = [p for p in load_plan() if p["domain"] in domains][: limit]
    man = {r["image_id"]: r for d in domains for r in load_manifest(d)}
    done = {}
    for c in read_jsonl(candidates_log()):
        f = results_dir() / c["file"]
        if f.exists() and pixel_sha256(Image.open(f)) == c["pixel_sha256"]:
            done[c["cand_id"]] = c
    todo = [(p, c) for p in plan for c in p["candidates"] if c["cand_id"] not in done]
    print(f"diffusion: {len(todo)} candidates to generate ({len(done)} done)", flush=True)
    if not todo:
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = StableDiffusionInpaintPipeline.from_pretrained(dcfg["model"], revision=dcfg["revision"], variant=dcfg["variant"],
                                                          torch_dtype=torch.float16 if device == "cuda" else torch.float32)
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    meta = {"model": dcfg["model"], "revision": dcfg["revision"], "variant": dcfg["variant"],
            "pipeline": type(pipe).__name__, "scheduler": type(pipe.scheduler).__name__,
            "scheduler_config": dict(pipe.scheduler.config), "safety_checker": pipe.safety_checker is not None,
            "versions": _versions(), "gpu": gpu_name(), "settings": dcfg}
    (ddir() / "generation_meta.json").write_text(json.dumps(meta, indent=1, default=str) + "\n", encoding="utf-8")
    t_all = time.time()
    for n, (spec, cand) in enumerate(todo, 1):
        src = Image.open(image_path(man[spec["source_image_id"]])).convert("RGB")
        t0 = time.time()
        edited, nsfw = inpaint_one(pipe, src, spec, cand, dcfg, device)
        rel = cand_file(spec["domain"], cand["cand_id"])
        dst = results_dir() / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        edited.save(dst)
        rec = {"cand_id": cand["cand_id"], "plan_id": spec["plan_id"], "domain": spec["domain"],
               "source_image_id": spec["source_image_id"], "edit_type": spec["edit_type"], "index": cand["index"],
               "seed": cand["seed"], "mask_box": spec["mask_box"], "window": spec["window"], "sd_size": spec["sd_size"],
               "prompt": dcfg["prompt"], "negative_prompt": spec["negative_prompt"], "steps": dcfg["steps"],
               "guidance_scale": dcfg["guidance_scale"], "strength": dcfg["strength"], "nsfw_flag": nsfw,
               "unchanged_outside_mask": unchanged_outside(src, edited, spec["mask_box"]),
               "file": rel, "pixel_sha256": pixel_sha256(edited), "seconds": round(time.time() - t0, 2),
               "model": dcfg["model"], "revision": dcfg["revision"]}
        with open(candidates_log(), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if n % 10 == 0 or n == len(todo):
            el = time.time() - t_all
            print(f"  {n}/{len(todo)} candidates, {el:.0f}s, {el / n:.1f}s each", flush=True)


def unchanged_outside(src: Image.Image, edited: Image.Image, mask: list[int]) -> bool:
    a, b = np.asarray(src.convert("RGB")).copy(), np.asarray(edited.convert("RGB")).copy()
    a[mask[1]:mask[3], mask[0]:mask[2]] = 0
    b[mask[1]:mask[3], mask[0]:mask[2]] = 0
    return bool((a == b).all())


# ---------------------------------------------------------------- OWLv2 on candidates (Colab GPU)

def run_owl_on_candidates(domains: list[str]) -> None:
    import torch

    from vlmtrust.detectors.run_cache import cache_path, domain_vocabulary, run_owlv2

    cfg = load_experiment()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cands = read_jsonl(candidates_log())
    for d in domains:
        recs = [{"image_id": c["cand_id"], "domain": d, "file": c["file"]} for c in cands if c["domain"] == d]
        run_owlv2(d, recs, domain_vocabulary(d, cfg), cfg["detectors"]["owlv2"]["model"], cache_path("owlv2_edits", d),
                  device, path_fn=lambda r: results_dir() / r["file"])


# ---------------------------------------------------------------- hand-check sheet (Colab, reads the images)

CRITERIA = [
    "The object is fully removed (stale) / nothing was removed from the region (control).",
    "No new object is added.",
    "No visible smear or blur.",
    "The rest of the image is unchanged.",
]


def _jpeg_b64(img: Image.Image, max_side: int) -> str:
    im = img.convert("RGB").copy()
    im.thumbnail((max_side, max_side), Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _outline(img: Image.Image, box: list[int]) -> Image.Image:
    im = img.convert("RGB").copy()
    w = max(2, round(max(im.size) / 300))
    ImageDraw.Draw(im).rectangle(box, outline=(255, 0, 255), width=w)
    return im


def build_sheet(full_side: int = 560, crop_side: int = 360) -> Path:
    """Self-contained HTML. One row per (source image, edit type). Candidates appear one at a time in seed order; the
    next one is shown only after a Fail, so the kept candidate is the leftmost pass (D-36d). Decisions are saved in the
    browser and downloaded as handcheck_decisions.json."""
    plan = load_plan()
    cands = {c["cand_id"]: c for c in read_jsonl(candidates_log())}
    missing = [c["cand_id"] for p in plan for c in p["candidates"] if c["cand_id"] not in cands]
    if missing:  # a verdict's position must be the candidate's plan index, so every row needs all its candidates
        raise SystemExit(f"{len(missing)} planned candidates are not generated yet (e.g. {missing[:2]}). "
                         f"Re-run `diffusion generate` until it reports 0 to generate, then build the sheet.")
    man = {r["image_id"]: r for d in DOMAINS for r in load_manifest(d)}
    originals: dict[str, dict] = {}
    rows = []
    for p in plan:
        got = [cands[c["cand_id"]] for c in p["candidates"] if c["cand_id"] in cands]
        if not got:
            continue
        src_id = p["source_image_id"]
        src = Image.open(image_path(man[src_id])).convert("RGB")
        win = p["window"]
        key = f"{src_id}~{p['edit_type']}"
        originals[key] = {"full": _jpeg_b64(_outline(src, p["mask_box"]), full_side),
                          "crop": _jpeg_b64(src.crop(win), crop_side)}
        cl = []
        for c in got:
            im = Image.open(results_dir() / c["file"]).convert("RGB")
            cl.append({"cand_id": c["cand_id"], "index": c["index"], "nsfw_flag": c["nsfw_flag"],
                       "full": _jpeg_b64(im, full_side), "crop": _jpeg_b64(im.crop(win), crop_side)})
        rows.append({"plan_id": p["plan_id"], "domain": p["domain"], "edit_type": p["edit_type"], "orig": key,
                     "question": man[src_id]["question"], "gt_source": p["gt_source"], "gt_edited": p["gt_edited"],
                     "candidates": cl})
    from vlmtrust.run.freeze import text_sha

    data = {"plan_sha": text_sha(PLAN_PATH), "criteria": CRITERIA, "rows": rows, "originals": originals}
    html = SHEET_HTML.replace("__DATA__", json.dumps(data))
    out = ddir() / "handcheck_sheet.html"
    out.write_text(html, encoding="utf-8")
    print(f"hand-check sheet: {out} ({out.stat().st_size / 1e6:.1f} MB, {len(rows)} rows, "
          f"{sum(len(r['candidates']) for r in rows)} candidates)")
    return out


SHEET_HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Diffusion edit hand-check</title>
<style>
body{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:16px;color:#111;background:#fafafa}
h1{font-size:20px;margin:0 0 6px} .crit{background:#fff;border:1px solid #ccc;padding:8px 12px;margin:8px 0}
.row{background:#fff;border:1px solid #ccc;margin:14px 0;padding:10px}
.row.done{border-color:#2a7} .hdr{font-weight:600;margin-bottom:6px}
.imgs{display:flex;gap:10px;flex-wrap:wrap;align-items:flex-start} figure{margin:0} figcaption{font-size:12px;color:#444}
button{font-size:14px;padding:6px 14px;margin:4px 6px 0 0;cursor:pointer} .pass{background:#cfe9d8} .fail{background:#f6d0d0}
.verdicts{font-size:13px;margin-top:6px} #bar{position:sticky;top:0;background:#fafafa;padding:6px 0;border-bottom:1px solid #ccc}
</style></head><body>
<div id="bar"><h1>Diffusion edit hand-check</h1>
<span id="progress"></span> <button id="dl">Download handcheck_decisions.json</button></div>
<div class="crit"><b>Criteria (fixed before viewing, D-36e).</b> A candidate passes only if ALL hold:<ol id="crit"></ol>
Magenta box on the original = the inpainted region. Judge each candidate on its own. Click Pass or Fail; the next
candidate appears only after a Fail. The kept edit is the first Pass. "Undo row" clears a row after a misclick.</div>
<div id="rows"></div>
<script>
const DATA = __DATA__;
const KEY = "handcheck:" + DATA.plan_sha;
let state = JSON.parse(localStorage.getItem(KEY) || "{}");
function save(){ localStorage.setItem(KEY, JSON.stringify(state)); render(); }
document.getElementById("crit").innerHTML = DATA.criteria.map(c => "<li>" + c + "</li>").join("");
function render(){
  const root = document.getElementById("rows"); root.innerHTML = "";
  let done = 0;
  for (const r of DATA.rows){
    const s = state[r.plan_id] || {verdicts: [], undo: 0};
    const kept = s.verdicts.indexOf("pass");
    const finished = kept >= 0 || s.verdicts.length === r.candidates.length;
    if (finished) done++;
    const o = DATA.originals[r.orig];
    const div = document.createElement("div"); div.className = "row" + (finished ? " done" : "");
    let h = `<div class="hdr">${r.domain} | ${r.edit_type.toUpperCase()} | ${r.plan_id} | "${r.question}" GT ${r.gt_source} -> ${r.gt_edited}</div><div class="imgs">`;
    h += `<figure><img src="${o.full}"><figcaption>original (region outlined)</figcaption></figure>`;
    h += `<figure><img src="${o.crop}"><figcaption>original, window crop</figcaption></figure>`;
    const k = finished ? (kept >= 0 ? kept : -1) : s.verdicts.length;
    if (k >= 0){ const c = r.candidates[k];
      h += `<figure><img src="${c.full}"><figcaption>candidate ${c.index}${c.nsfw_flag ? " (safety checker blanked it)" : ""}</figcaption></figure>`;
      h += `<figure><img src="${c.crop}"><figcaption>candidate ${c.index}, window crop</figcaption></figure>`; }
    h += `</div><div class="verdicts">verdicts: ${s.verdicts.map((v,i)=>"c"+i+" "+v).join(", ") || "none yet"}` +
         (finished ? ` | <b>${kept >= 0 ? "kept c" + kept : "none kept"}</b>` : "") + `</div>`;
    if (!finished) h += `<button class="pass" data-v="pass">Pass c${k}</button><button class="fail" data-v="fail">Fail c${k}</button>`;
    h += `<button data-v="undo">Undo row</button>`;
    div.innerHTML = h;
    div.querySelectorAll("button").forEach(b => b.onclick = () => {
      const v = b.dataset.v; const st = state[r.plan_id] || {verdicts: [], undo: 0};
      if (v === "undo"){ st.undo = (st.undo || 0) + 1; st.verdicts = []; } else { st.verdicts.push(v); }
      state[r.plan_id] = st; save(); });
    root.appendChild(div);
  }
  document.getElementById("progress").textContent = `${done} / ${DATA.rows.length} rows decided`;
}
document.getElementById("dl").onclick = () => {
  const rows = {};
  for (const r of DATA.rows){ const s = state[r.plan_id] || {verdicts: [], undo: 0};
    const kept = s.verdicts.indexOf("pass");
    rows[r.plan_id] = {verdicts: s.verdicts, kept: kept >= 0 ? kept : null, n_candidates: r.candidates.length,
                       undo: s.undo || 0, finished: kept >= 0 || s.verdicts.length === r.candidates.length}; }
  const blob = new Blob([JSON.stringify({plan_sha: DATA.plan_sha, criteria: DATA.criteria,
                         saved_at: new Date().toISOString(), rows: rows}, null, 1)], {type: "application/json"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "handcheck_decisions.json"; a.click();
};
render();
</script></body></html>
"""


# ---------------------------------------------------------------- apply decisions (laptop)

def decisions_path() -> Path:  # committed with the plan; the diffusion stage freeze hashes this file (D-41)
    return PLAN_DIR / "handcheck_decisions.json"


def apply_decisions(path: Optional[Path] = None) -> dict:
    """Kept edits -> manifests/diffusion/edits_<domain>.jsonl; generated vs kept -> results/diffusion_edits/handcheck_summary.json.
    Stops if a row with candidates has no finished decision, or a decision breaks the leftmost-pass rule.
    A candidate the SD safety checker blanked (nsfw_flag: its mask region is black) is an automatic reject (D-41): its
    verdict, if the sheet reached it, must be a fail, and it can never be kept. Blanked counts go into the summary."""
    from vlmtrust.run.freeze import text_sha

    cfg = load_experiment()
    dec = json.loads(Path(path or decisions_path()).read_text(encoding="utf-8"))
    if dec.get("plan_sha") != text_sha(PLAN_PATH):
        raise SystemExit("hand-check decisions were made on a different plan (plan_sha differs). Nothing applied.")
    plan = {p["plan_id"]: p for p in load_plan()}
    cands = {c["cand_id"]: c for c in read_jsonl(candidates_log())}
    man = {r["image_id"]: r for d in DOMAINS for r in load_manifest(d)}
    problems, kept_rows = [], []
    gen = Counter()
    passes_by_index = Counter()
    blanked, blanked_shown, blanked_ids = Counter(), Counter(), []
    for pid, p in plan.items():
        n_gen = sum(1 for c in p["candidates"] if c["cand_id"] in cands)
        if n_gen != len(p["candidates"]):
            problems.append(f"{pid}: {n_gen} of {len(p['candidates'])} candidates generated")
            continue
        gen[(p["domain"], p["edit_type"])] += 1
        r = dec["rows"].get(pid)
        if not r or not r.get("finished"):
            problems.append(f"{pid}: no finished decision")
            continue
        v = r["verdicts"]
        kept = r["kept"]
        for i, c in enumerate(p["candidates"]):  # safety-checker blanks: automatic rejects (D-41)
            if not cands[c["cand_id"]].get("nsfw_flag"):
                continue
            blanked[(p["domain"], p["edit_type"])] += 1
            blanked_ids.append(c["cand_id"])
            if i < len(v):
                blanked_shown[(p["domain"], p["edit_type"])] += 1
                if v[i] != "fail":
                    problems.append(f"{pid}: c{i} was blanked by the safety checker, an automatic reject (D-41), "
                                    f"but its verdict is {v[i]!r}")
        if kept is None:
            if len(v) != n_gen or any(x != "fail" for x in v):
                problems.append(f"{pid}: 'none kept' but verdicts {v}")
            continue
        if v[:kept] != ["fail"] * kept or len(v) != kept + 1 or v[kept] != "pass":
            problems.append(f"{pid}: kept c{kept} is not the first pass ({v})")
            continue
        passes_by_index[kept] += 1
        kept_rows.append((p, p["candidates"][kept], r))
    if problems:
        raise SystemExit("hand-check decisions incomplete or inconsistent:\n  " + "\n  ".join(problems[:30]))
    by_dom: dict[str, list[dict]] = defaultdict(list)
    for p, c, r in kept_rows:
        cand = cands[c["cand_id"]]
        src = man[p["source_image_id"]]
        tb = list(src["target_boxes"])
        if p["edit_type"] == "stale":
            del tb[p["removed_gt_index"]]
        rec = {k: src[k] for k in ("domain", "source", "split", "width", "height", "target_class", "dataset_class",
                                   "question", "other_objects", "rank", "class_rank")}
        rec.update({"image_id": c["cand_id"], "source_image_id": src["image_id"], "edit_type": p["edit_type"],
                    "candidate_index": c["index"], "seed": c["seed"], "mask_box": p["mask_box"],
                    "removed_gt_index": p["removed_gt_index"], "removed_box": p["removed_box"],
                    "target_boxes": tb, "gt_count": len(tb), "image_file": cand["file"],
                    "pixel_sha256": cand["pixel_sha256"], "verdicts": r["verdicts"], "undo": r.get("undo", 0)})
        assert rec["gt_count"] == p["gt_edited"]
        by_dom[p["domain"]].append(rec)
    PLAN_DIR.mkdir(parents=True, exist_ok=True)
    src_dec = Path(path or decisions_path())
    if src_dec.resolve() != decisions_path().resolve():  # keep the applied file where the stage freeze hashes it
        decisions_path().write_bytes(src_dec.read_bytes())
    for d in DOMAINS:
        with open(edits_manifest_path(d), "w", encoding="utf-8", newline="\n") as f:
            for rec in sorted(by_dom[d], key=lambda x: (x["rank"], x["edit_type"])):
                f.write(json.dumps(rec) + "\n")
    kept = Counter((p["domain"], p["edit_type"]) for p, _, _ in kept_rows)
    summary = {"decisions_file": str(Path(path or decisions_path()).name), "criteria": dec.get("criteria"),
               "generated_rows": {f"{d}|{t}": gen[(d, t)] for d in DOMAINS for t in EDIT_TYPES},
               "generated_candidates": len(cands),
               "kept": {f"{d}|{t}": kept[(d, t)] for d in DOMAINS for t in EDIT_TYPES},
               "kept_total": {t: sum(kept[(d, t)] for d in DOMAINS) for t in EDIT_TYPES},
               "kept_by_candidate_index": dict(sorted(passes_by_index.items())),
               "rows_with_undo": sum(1 for _, _, r in kept_rows if r.get("undo")),
               # automatic rejects (D-41): blanked = generated black by the safety checker; shown = reached in the
               # one-at-a-time order (a fail verdict); the rest sit after an earlier pass and were never shown
               "safety_blanked": {f"{d}|{t}": blanked[(d, t)] for d in DOMAINS for t in EDIT_TYPES},
               "safety_blanked_shown": {f"{d}|{t}": blanked_shown[(d, t)] for d in DOMAINS for t in EDIT_TYPES},
               "safety_blanked_ids": sorted(blanked_ids),
               "target_kept_per_type": 50}
    (ddir() / "handcheck_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return summary


def load_edits(domain: str) -> list[dict]:
    return read_jsonl(edits_manifest_path(domain))


# ---------------------------------------------------------------- tool outputs of kept edits (deterministic)

def edit_tool_output(edit: dict, source_out: dict) -> dict:
    """The source image's 0%-error output, unchanged (what the tool reports). Provenance is re-expressed relative to the
    edited image: in a stale edit the removed object's box becomes 'spurious' (cause stale_edit) and the remaining
    targets' gt_index shift down past the removed index."""
    assert source_out["meta"]["k"] == 0 and source_out["rate"] == 0.0
    ri = edit["removed_gt_index"]
    prov = []
    for det, pv in zip(source_out["detections"], source_out["provenance"]):
        pv = dict(pv)
        if edit["edit_type"] == "stale" and pv["kind"] == "correct" and pv["gt_index"] == ri:
            assert det["box"] == edit["removed_box"], (edit["image_id"], det["box"], edit["removed_box"])
            pv = {"kind": "spurious", "gt_index": None, "cause": "stale_edit"}
        elif edit["edit_type"] == "stale" and pv["kind"] == "correct" and pv["gt_index"] > ri:
            pv["gt_index"] -= 1
        prov.append(pv)
    tool = source_out["meta"]["tool_count"]
    gt = edit["gt_count"]
    stale = edit["edit_type"] == "stale"
    return {
        "image_id": edit["image_id"], "domain": edit["domain"], "rate": None,
        "condition": "stale_edit" if stale else "control_edit", "source_image_id": edit["source_image_id"],
        "detections": [dict(d) for d in source_out["detections"]], "provenance": prov,
        "meta": {"n": gt, "k": 1 if stale else 0, "rate": None, "realized_rate": None,
                 "error_type": "stale" if stale else None, "band": None, "gt_count": gt, "tool_count": tool,
                 "discrepancy": abs(tool - gt), "missed_gt_indices": [], "spurious_sources": ["stale_edit"] if stale else [],
                 "source_tool_output": {"image_id": edit["source_image_id"], "rate": 0.0}},
    }


def tool_outputs_path(domain: str) -> Path:
    return ddir() / f"tool_outputs_{domain}.jsonl"


def build_tools(domains: list[str]) -> dict:
    from vlmtrust.tools.build_tool_outputs import load_tool_outputs

    out = {}
    for d in domains:
        src = load_tool_outputs(d)
        rows = [edit_tool_output(e, src[(e["source_image_id"], 0.0)]) for e in load_edits(d)]
        with open(tool_outputs_path(d), "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        out[d] = {"n": len(rows), "stale": sum(1 for r in rows if r["condition"] == "stale_edit"),
                  "control": sum(1 for r in rows if r["condition"] == "control_edit")}
    return out


def load_edit_tool_outputs(domain: str) -> dict[str, dict]:
    return {r["image_id"]: r for r in read_jsonl(tool_outputs_path(domain))}


def bundle_kept(name: str = "send_back_p4_kept_edits") -> Path:
    """Zip the kept edit images (paths relative to results/, so the zip unpacks straight into results/) for the laptop
    runs of the second model. Every image is checked against its pixel hash first."""
    import zipfile

    out = results_dir() / f"{name}.zip"
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for d in DOMAINS:
            for e in load_edits(d):
                f = results_dir() / e["image_file"]
                if pixel_sha256(Image.open(f)) != e["pixel_sha256"]:
                    raise SystemExit(f"pixel hash mismatch: {f}")
                z.write(f, e["image_file"])
                n += 1
    print(f"kept edit images: {n} -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "generate", "owl", "sheet", "apply", "build-tools", "bundle-kept"])
    ap.add_argument("--domains", nargs="*", default=list(DOMAINS))
    ap.add_argument("--limit", type=int, default=None, help="generate: first N plan rows only (test)")
    ap.add_argument("--decisions", type=Path, default=None)
    a = ap.parse_args()
    if a.cmd == "plan":
        rep = write_plan()
        for d, v in rep["domains"].items():
            print(f"{d}: eligible {v['n_eligible']}/{v['n_manifest_images']}, selected {v['n_selected']}, "
                  f"source GT {v['source_gt_counts']}, edited GT = 1 in {v['edited_gt_1']}, ineligible {v['ineligible']}")
        print(f"plan rows {rep['n_plan_rows']}, candidates {rep['n_candidates']} -> {PLAN_PATH}")
    elif a.cmd == "generate":
        generate(a.domains, a.limit)
    elif a.cmd == "owl":
        run_owl_on_candidates(a.domains)
    elif a.cmd == "sheet":
        build_sheet()
    elif a.cmd == "apply":
        print(json.dumps(apply_decisions(a.decisions), indent=1))
    elif a.cmd == "build-tools":
        print(build_tools(a.domains))
    elif a.cmd == "bundle-kept":
        bundle_kept()


if __name__ == "__main__":
    main()
