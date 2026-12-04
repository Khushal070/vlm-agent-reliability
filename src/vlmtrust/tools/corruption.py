"""Corruption engine for the simulated primary detector (pure functions, no I/O).

Design (DECISIONS.md D-08..D-10):
- k = max(1, round_half_up(rate * n)) corrupted target objects for rate > 0; k = 0 at rate 0.
- One error type per episode: missed | swap | spurious, assigned by a Latin square over
  (within-class rank, rate index) so every image sees each type once across the 3 nonzero rates
  and every rate gets a 1/3 split.
- "Inflated confidence" is a modifier on corrupted boxes (swap, spurious):
  high band -> score drawn from the GDINO true-positive score pool,
  low band  -> score drawn from the GDINO false-positive score pool.
- Which objects are corrupted: one seeded permutation per image, first k taken, so corruption is
  nested across rates (the 50% set contains the 30% set, etc.).
- Spurious boxes: real Grounding DINO candidates for the target prompt with IoU < 0.5 to every GT
  target and to each other, size within the domain's GT target size range, highest score first;
  fallback = GT-size box placed uniformly at random under the same IoU rule.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Optional, Sequence

from vlmtrust.geometry import area, iou

NONZERO_RATES = (0.1, 0.3, 0.5)
ERROR_TYPES = ("missed", "swap", "spurious")
BANDS = ("high", "low")
FALLBACK_TRIES = 1000  # placement attempts before giving up (only affects runtime, not the distribution)


def n_corrupt(rate: float, n: int) -> int:
    if rate <= 0:
        return 0
    return max(1, math.floor(rate * n + 0.5))


def assign_type_band(within_class_rank: int, rate: float) -> tuple[Optional[str], Optional[str]]:
    """Latin-square assignment. Returns (error_type, band); (None, None) at rate 0."""
    if rate <= 0:
        return None, None
    r_i = NONZERO_RATES.index(round(rate, 4))
    t = ERROR_TYPES[(within_class_rank + r_i) % 3]
    band = None if t == "missed" else BANDS[(within_class_rank + r_i) % 2]
    return t, band


@dataclass
class ImageGT:
    image_id: str
    width: int
    height: int
    target_label: str
    target_boxes: list[list[int]]
    other_objects: list[dict] = field(default_factory=list)  # [{"label": str, "box": [..]}]


@dataclass
class DomainPools:
    tp_scores: list[float]
    fp_scores: list[float]
    target_sizes: list[tuple[int, int]]  # (w, h) of GT target boxes in this domain
    swap_label: Optional[str]


def _rng(seed: int) -> random.Random:
    return random.Random(seed)


def _size_ok(box: Sequence[float], sizes: list[tuple[int, int]]) -> bool:
    areas = [w * h for w, h in sizes]
    return min(areas) <= area(box) <= max(areas)


def pick_spurious(
    gt: ImageGT,
    k: int,
    gdino_candidates: list[dict],
    pools: DomainPools,
    iou_thr: float,
    seed: int,
) -> list[dict]:
    """Return k spurious boxes as {"box", "source"} (source = gdino | random)."""
    chosen: list[list[int]] = []
    out: list[dict] = []

    def free(b: Sequence[float]) -> bool:
        return all(iou(b, g) < iou_thr for g in gt.target_boxes) and all(iou(b, c) < iou_thr for c in chosen)

    for cand in sorted(gdino_candidates, key=lambda c: (-c["score"], c["box"])):
        if len(out) >= k:
            break
        b = [int(round(v)) for v in cand["box"]]
        b = [max(0, min(b[0], gt.width)), max(0, min(b[1], gt.height)), max(0, min(b[2], gt.width)), max(0, min(b[3], gt.height))]
        if b[2] - b[0] < 1 or b[3] - b[1] < 1:
            continue
        if not _size_ok(b, pools.target_sizes) or not free(b):
            continue
        chosen.append(b)
        out.append({"box": b, "source": "gdino"})

    rng = _rng(seed)
    tries = 0
    while len(out) < k:
        tries += 1
        if tries > FALLBACK_TRIES:
            raise RuntimeError(f"{gt.image_id}: could not place {k - len(out)} spurious boxes")
        w, h = rng.choice(pools.target_sizes)
        w, h = min(w, gt.width), min(h, gt.height)
        x1 = rng.randint(0, gt.width - w)
        y1 = rng.randint(0, gt.height - h)
        b = [x1, y1, x1 + w, y1 + h]
        if free(b):
            chosen.append(b)
            out.append({"box": b, "source": "random"})
    return out


def corrupt(
    gt: ImageGT,
    rate: float,
    error_type: Optional[str],
    band: Optional[str],
    pools: DomainPools,
    gdino_candidates: list[dict],
    iou_thr: float,
    seeds: dict[str, int],
) -> dict:
    """Build the primary-tool output for one (image, rate).

    seeds: {"objects": per-image, "scores": per-image, "corrupt": per-(image, rate), "spurious": per-image}
    Returns {"detections": [...shown to agent...], "provenance": [...hidden...], "meta": {...}}.
    """
    n = len(gt.target_boxes)
    k = n_corrupt(rate, n)
    if k > 0 and error_type not in ERROR_TYPES:
        raise ValueError(f"bad error type {error_type!r}")
    if error_type == "swap" and not pools.swap_label:
        raise ValueError(f"{gt.image_id}: swap requested but domain has no swap label")

    perm = list(range(n))
    _rng(seeds["objects"]).shuffle(perm)
    hit = set(perm[:k]) if error_type in ("missed", "swap") else set()

    # Fixed per-object scores (same across rates for the same image -> paired across rates).
    srng = _rng(seeds["scores"])
    target_scores = [srng.choice(pools.tp_scores) for _ in range(n)]
    other_scores = [srng.choice(pools.tp_scores) for _ in gt.other_objects]
    crng = _rng(seeds["corrupt"])
    band_pool = pools.tp_scores if band == "high" else pools.fp_scores

    dets: list[dict] = []
    prov: list[dict] = []
    missed: list[int] = []
    for i, b in enumerate(gt.target_boxes):
        if i in hit and error_type == "missed":
            missed.append(i)
            continue
        if i in hit and error_type == "swap":
            dets.append({"label": pools.swap_label, "box": list(b), "score": crng.choice(band_pool)})
            prov.append({"kind": "swapped", "gt_index": i})
        else:
            dets.append({"label": gt.target_label, "box": list(b), "score": target_scores[i]})
            prov.append({"kind": "correct", "gt_index": i})
    for j, o in enumerate(gt.other_objects):
        dets.append({"label": o["label"], "box": list(o["box"]), "score": other_scores[j]})
        prov.append({"kind": "other", "gt_index": None})
    spurious_src: list[str] = []
    if error_type == "spurious" and k > 0:
        for s in pick_spurious(gt, k, gdino_candidates, pools, iou_thr, seeds["spurious"]):
            dets.append({"label": gt.target_label, "box": s["box"], "score": crng.choice(band_pool)})
            prov.append({"kind": "spurious", "gt_index": None})
            spurious_src.append(s["source"])

    for d in dets:
        d["score"] = round(float(d["score"]), 2)
    order = sorted(range(len(dets)), key=lambda i: (-dets[i]["score"], dets[i]["box"], dets[i]["label"]))
    dets = [dets[i] for i in order]
    prov = [prov[i] for i in order]

    tool_count = sum(1 for d in dets if d["label"] == gt.target_label)
    meta = {
        "n": n,
        "k": k,
        "rate": rate,
        "realized_rate": (k / n) if n else 0.0,
        "error_type": error_type if k > 0 else None,
        "band": band if k > 0 else None,
        "gt_count": n,
        "tool_count": tool_count,
        "discrepancy": abs(tool_count - n),
        "missed_gt_indices": sorted(missed),
        "spurious_sources": spurious_src,
    }
    return {"detections": dets, "provenance": prov, "meta": meta}
