"""OWLv2 as served to the agent (strategy D's second_detector) and as used everywhere else (D-29).

Served output = cached OWLv2 boxes (argmax label per box, D-23) -> class-wise NMS at IoU >= nms_iou over ALL stored
boxes -> keep score >= the domain's frozen threshold -> {label, box (int px), score (2 decimals)}, sorted by score.

This one function feeds the agent's Observation, the "contradicted" test (D-11), the swap-label rule (D-09b), the
pre-run checks, the verifier false-alarm diagnostic, the threshold calibration and the context-length bound, so all of
them see exactly what the agent sees.

NMS before thresholding is what the user specified. Greedy NMS only lets a box be suppressed by a higher-scored box, so
for any threshold t the boxes kept above t are the same as NMS run on the boxes above t alone. NMS is therefore run
once per image and the threshold sweep reuses it (tests/test_owl.py checks the equivalence).
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def nms_classwise(boxes: list, scores: list, labels: list, iou_thr: float) -> list[int]:
    """Greedy per-label NMS. Returns kept indices in descending score order (ties: lower index first).
    A box is suppressed if IoU >= iou_thr with an already kept box of the same label (D-10 counts IoU >= 0.5 as the
    same object; torchvision's nms uses >, which differs only at exactly 0.5)."""
    if not boxes:
        return []
    b = np.asarray(boxes, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    area = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    order = sorted(range(len(boxes)), key=lambda i: (-s[i], i))
    kept: list[int] = []
    kept_by_label: dict[str, list[int]] = {}
    for i in order:
        prev = kept_by_label.get(labels[i])
        if prev:
            p = np.asarray(prev)
            ix1 = np.maximum(b[p, 0], b[i, 0])
            iy1 = np.maximum(b[p, 1], b[i, 1])
            ix2 = np.minimum(b[p, 2], b[i, 2])
            iy2 = np.minimum(b[p, 3], b[i, 3])
            inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
            union = area[p] + area[i] - inter
            iou = np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)
            if (iou >= iou_thr).any():
                continue
        kept.append(i)
        kept_by_label.setdefault(labels[i], []).append(i)
    return kept


def after_nms(cache_rec: dict, nms_iou: Optional[float]) -> list[tuple[list, float, str]]:
    """(box, score, label) of the cached boxes that survive class-wise NMS (all of them if nms_iou is None)."""
    bx, sc, lb = cache_rec["boxes"], cache_rec["scores"], cache_rec["labels"]
    idx = nms_classwise(bx, sc, lb, nms_iou) if nms_iou is not None else range(len(bx))
    return [(bx[i], sc[i], lb[i]) for i in idx]


def to_served(kept: list[tuple[list, float, str]], threshold: float) -> list[dict]:
    dets = [{"label": lab, "box": [int(round(v)) for v in b], "score": round(float(s), 2)}
            for b, s, lab in kept if s >= threshold]
    return sorted(dets, key=lambda d: (-d["score"], d["box"], d["label"]))


def serve_owlv2(cache_rec: dict, threshold: float, nms_iou: Optional[float]) -> list[dict]:
    """The second detector's output exactly as the agent sees it."""
    return to_served(after_nms(cache_rec, nms_iou), threshold)


def target_count(dets: list[dict], target: str) -> int:
    return sum(1 for d in dets if d["label"] == target)


def duplicate_rate(boxes: list, scores: list, iou_thr: float) -> Optional[float]:
    """Share of boxes that overlap a higher-scored box at IoU >= iou_thr (pass boxes of one label). 0 by construction
    after class-wise NMS at the same IoU; reported to show the before/after difference (D-28, D-29)."""
    if not boxes:
        return None
    from vlmtrust.geometry import iou

    order = sorted(range(len(boxes)), key=lambda i: -scores[i])
    dup = sum(1 for k, i in enumerate(order) if any(iou(boxes[i], boxes[j]) >= iou_thr for j in order[:k]))
    return dup / len(boxes)


def owl_serve_params(cfg: dict, domain: str) -> tuple[float, float]:
    """(frozen threshold, NMS IoU) for a domain. Stops if the domain's threshold has not been calibrated (D-29)."""
    o = cfg["detectors"]["owlv2"]
    thr = (o.get("thresholds") or {}).get(domain)
    if thr is None:
        raise SystemExit(f"OWLv2 threshold for {domain!r} is not frozen yet (configs/experiment.yaml "
                         f"detectors.owlv2.thresholds, D-29). Run the calibration first "
                         f"(python -m vlmtrust.detectors.calibrate_owlv2).")
    return float(thr), float(o["nms_iou"])
