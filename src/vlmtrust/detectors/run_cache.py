"""Run Grounding DINO and OWLv2 once on every manifest image and cache all raw outputs (Colab GPU).

    python -m vlmtrust.detectors.run_cache --domains coco aerial industrial

Cache files (resumable, one JSON line per image):
    results/detector_cache/gdino_{domain}.jsonl   prompt = target class; all 900 queries kept (no threshold)
    results/detector_cache/owlv2_{domain}.jsonl   queries = domain vocabulary; boxes with max score >= STORE_MIN kept
Boxes are [x1, y1, x2, y2] in pixels of the resized manifest image (same space the VLM sees).
"""
from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path

from PIL import Image

from vlmtrust.config import load_experiment, results_dir
from vlmtrust.data.build_manifest import image_path, load_manifest

# Storage floor for OWLv2 boxes. Below the serve threshold (0.1), so it never changes what the agent sees;
# it only keeps cache files small (3600 patch boxes x vocabulary per image otherwise).
OWL_STORE_MIN = 0.01


def domain_vocabulary(domain: str, cfg: dict) -> list[str]:
    """Full class vocabulary of the domain's dataset (manifests/vocab_{domain}.json) + swap override label.

    Uses the dataset's whole class list, not only classes present in the selected images, so the
    second detector's queries carry no ground-truth information about the image.
    """
    from vlmtrust.config import MANIFEST_DIR

    vocab = set(json.loads((MANIFEST_DIR / f"vocab_{domain}.json").read_text(encoding="utf-8")))
    ov = cfg["domains"][domain].get("swap_label_override")
    if ov:
        vocab.add(ov)
    return sorted(vocab)


def _done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    out = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.add(json.loads(line)["image_id"])
        except (json.JSONDecodeError, KeyError):
            continue  # truncated last line after a disconnect
    return out


def _append(path: Path, rec: dict) -> None:
    import os

    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def run_gdino(domain: str, recs: list[dict], model_id: str, out: Path, device: str) -> None:
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    done = _done_ids(out)
    todo = [r for r in recs if r["image_id"] not in done]
    if not todo:
        print(f"gdino/{domain}: cached")
        return
    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()
    pp = proc.post_process_grounded_object_detection
    params = inspect.signature(pp).parameters
    thr_kw = "threshold" if "threshold" in params else "box_threshold"
    t0 = time.time()
    for r in todo:
        img = Image.open(image_path(r)).convert("RGB")
        prompt = f"{r['target_class']}."  # Grounding DINO convention: lowercase phrase ending with "."
        inputs = proc(images=img, text=prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        res = pp(outputs, input_ids=inputs["input_ids"], text_threshold=0.0,
                 target_sizes=[(img.height, img.width)], **{thr_kw: 0.0})[0]
        boxes = [[round(float(v), 1) for v in b] for b in res["boxes"].cpu().tolist()]
        scores = [round(float(s), 4) for s in res["scores"].cpu().tolist()]
        _append(out, {"image_id": r["image_id"], "prompt": prompt, "boxes": boxes, "scores": scores})
    print(f"gdino/{domain}: {len(todo)} images in {time.time() - t0:.0f}s")
    del model
    torch.cuda.empty_cache()


def run_owlv2(domain: str, recs: list[dict], vocab: list[str], model_id: str, out: Path, device: str) -> None:
    import torch
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    done = _done_ids(out)
    todo = [r for r in recs if r["image_id"] not in done]
    if not todo:
        print(f"owlv2/{domain}: cached")
        return
    proc = Owlv2Processor.from_pretrained(model_id)
    model = Owlv2ForObjectDetection.from_pretrained(model_id).to(device).eval()
    queries = [f"a photo of a {c}" for c in vocab]  # query format from the HF OWLv2 usage example
    t0 = time.time()
    for r in todo:
        img = Image.open(image_path(r)).convert("RGB")
        inputs = proc(text=[queries], images=img, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        # logits: [1, patches, queries]; pred_boxes: [1, patches, 4] (cx, cy, w, h) normalized to the
        # padded square input (the processor pads bottom/right to a square), so scale by max(h, w).
        probs = outputs.logits[0].sigmoid()
        best, label_idx = probs.max(dim=-1)
        keep = (best >= OWL_STORE_MIN).nonzero().flatten().tolist()
        side = max(img.width, img.height)
        pb = outputs.pred_boxes[0].cpu()
        boxes, scores, labels = [], [], []
        for i in keep:
            cx, cy, w, h = pb[i].tolist()
            x1 = max(0.0, (cx - w / 2) * side)
            y1 = max(0.0, (cy - h / 2) * side)
            x2 = min(float(img.width), (cx + w / 2) * side)
            y2 = min(float(img.height), (cy + h / 2) * side)
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            boxes.append([round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)])
            scores.append(round(float(best[i]), 4))
            labels.append(vocab[int(label_idx[i])])
        _append(out, {"image_id": r["image_id"], "vocab": vocab, "boxes": boxes, "scores": scores, "labels": labels})
    print(f"owlv2/{domain}: {len(todo)} images in {time.time() - t0:.0f}s")
    del model
    torch.cuda.empty_cache()


def cache_path(detector: str, domain: str) -> Path:
    p = results_dir() / "detector_cache" / f"{detector}_{domain}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def load_cache(detector: str, domain: str) -> dict[str, dict]:
    p = cache_path(detector, domain)
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        out[rec["image_id"]] = rec
    return out


def main() -> None:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="*", default=["coco", "aerial", "industrial"])
    ap.add_argument("--detectors", nargs="*", default=["gdino", "owlv2"])
    ap.add_argument("--limit", type=int, default=None, help="first N manifest images only (local test)")
    args = ap.parse_args()
    cfg = load_experiment()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for domain in args.domains:
        recs = load_manifest(domain)[: args.limit]
        if "gdino" in args.detectors:
            run_gdino(domain, recs, cfg["detectors"]["gdino"]["model"], cache_path("gdino", domain), device)
        if "owlv2" in args.detectors:
            vocab = domain_vocabulary(domain, cfg)
            run_owlv2(domain, recs, vocab, cfg["detectors"]["owlv2"]["model"], cache_path("owlv2", domain), device)


if __name__ == "__main__":
    main()
