"""Offline stage after detector caching: confidence pools, swap labels, corrupted primary-tool outputs.

    python -m vlmtrust.tools.build_tool_outputs --domains coco aerial industrial

Writes
    results/gdino_conf_stats.json         GDINO TP/FP scores per domain (IoU >= 0.5 greedy match, score >= box threshold)
    results/swap_labels.json              swap label per (domain, target class) + how it was chosen
    results/tool_outputs/{domain}.jsonl   one record per (image, rate): detections shown to the agent + hidden provenance
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

from vlmtrust.config import load_experiment, results_dir, stable_seed
from vlmtrust.data.build_manifest import load_manifest, swap_labels
from vlmtrust.detectors.run_cache import load_cache
from vlmtrust.geometry import iou
from vlmtrust.tools.corruption import DomainPools, ImageGT, assign_type_band, corrupt


def greedy_match(boxes, scores, gt_boxes, iou_thr):
    """Score-ordered greedy matching (PASCAL VOC / COCO style). Returns (tp_scores, fp_scores)."""
    order = sorted(range(len(boxes)), key=lambda i: -scores[i])
    used = set()
    tp, fp = [], []
    for i in order:
        best_j, best_iou = None, 0.0
        for j, g in enumerate(gt_boxes):
            if j in used:
                continue
            v = iou(boxes[i], g)
            if v > best_iou:
                best_j, best_iou = j, v
        if best_j is not None and best_iou >= iou_thr:
            used.add(best_j)
            tp.append(scores[i])
        else:
            fp.append(scores[i])
    return tp, fp


def conf_stats(domains, cfg, limit=None) -> dict:
    thr = cfg["detectors"]["gdino"]["box_threshold"]
    iou_thr = cfg["matching"]["iou_threshold"]
    out = {"box_threshold": thr, "iou_threshold": iou_thr, "domains": {}}
    for d in domains:
        recs = {r["image_id"]: r for r in load_manifest(d)[:limit]}
        cache = load_cache("gdino", d)
        tp_all, fp_all, n_gt = [], [], 0
        for iid, r in recs.items():
            c = cache[iid]
            keep = [i for i, s in enumerate(c["scores"]) if s >= thr]
            tp, fp = greedy_match([c["boxes"][i] for i in keep], [c["scores"][i] for i in keep], r["target_boxes"], iou_thr)
            tp_all += tp
            fp_all += fp
            n_gt += len(r["target_boxes"])
        out["domains"][d] = {
            "n_images": len(recs), "n_gt": n_gt, "n_tp": len(tp_all), "n_fp": len(fp_all),
            "recall": len(tp_all) / n_gt if n_gt else None,
            "precision": len(tp_all) / (len(tp_all) + len(fp_all)) if (tp_all or fp_all) else None,
            "tp_scores": sorted(tp_all), "fp_scores": sorted(fp_all),
        }
    out["pooled"] = {
        "tp_scores": sorted(s for v in out["domains"].values() for s in v["tp_scores"]),
        "fp_scores": sorted(s for v in out["domains"].values() for s in v["fp_scores"]),
    }
    return out


def pick_pool(stats: dict, domain: str, kind: str, min_size: int) -> tuple[list[float], str]:
    dom = stats["domains"][domain][f"{kind}_scores"]
    if len(dom) >= min_size:
        return dom, "domain"
    return stats["pooled"][f"{kind}_scores"], "pooled"


def measured_swap_labels(domain: str, cfg: dict, limit=None) -> dict[str, dict]:
    """Swap label = non-target class OWLv2 most often assigns to GT target boxes (IoU >= 0.5, score >= serve threshold).
    Fallback: most frequent co-occurring GT class. Override from config wins (single-class datasets)."""
    recs = load_manifest(domain)[:limit]
    override = cfg["domains"][domain].get("swap_label_override")
    thr = cfg["detectors"]["owlv2"]["threshold"]
    iou_thr = cfg["matching"]["iou_threshold"]
    cache = load_cache("owlv2", domain)
    fallback = swap_labels(recs)
    out = {}
    for target in sorted({r["target_class"] for r in recs}):
        if override:
            out[target] = {"label": override, "method": "config_override"}
            continue
        conf: Counter = Counter()
        for r in (x for x in recs if x["target_class"] == target):
            c = cache[r["image_id"]]
            for g in r["target_boxes"]:
                labs = {lab for b, s, lab in zip(c["boxes"], c["scores"], c["labels"])
                        if s >= thr and lab != target and iou(b, g) >= iou_thr}
                conf.update(labs)
        if conf:
            lab = min(conf.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            out[target] = {"label": lab, "method": "owlv2_confusion", "top": conf.most_common(5)}
        else:
            out[target] = {"label": fallback[target], "method": "cooccurrence_fallback"}
    return out


def build(domains: list[str], limit=None) -> None:
    cfg = load_experiment()
    rdir = results_dir()
    stats = conf_stats(domains, cfg, limit)
    (rdir / "gdino_conf_stats.json").write_text(json.dumps(stats, indent=1))
    min_pool = cfg["conf_pool_min_size"]
    iou_thr = cfg["matching"]["iou_threshold"]
    all_swaps = {}
    for d in domains:
        recs = load_manifest(d)[:limit]
        swaps = measured_swap_labels(d, cfg, limit)
        all_swaps[d] = swaps
        tp, tp_src = pick_pool(stats, d, "tp", min_pool)
        fp, fp_src = pick_pool(stats, d, "fp", min_pool)
        gcache = load_cache("gdino", d)
        sizes_by_cls: dict[str, list[tuple[int, int]]] = {}
        for r in recs:
            sizes_by_cls.setdefault(r["target_class"], []).extend((b[2] - b[0], b[3] - b[1]) for b in r["target_boxes"])
        out_path = rdir / "tool_outputs" / f"{d}.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        n = 0
        with open(out_path, "w", encoding="utf-8") as f:
            for r in recs:
                gt = ImageGT(r["image_id"], r["width"], r["height"], r["target_class"], r["target_boxes"], r["other_objects"])
                pools = DomainPools(tp, fp, sizes_by_cls[r["target_class"]], swaps[r["target_class"]]["label"])
                g = gcache[r["image_id"]]
                cands = [{"box": b, "score": s} for b, s in zip(g["boxes"], g["scores"])]
                for rate in cfg["error_rates"]:
                    etype, band = assign_type_band(r["class_rank"], rate)
                    seeds = {
                        "objects": stable_seed(r["image_id"], "objects"),
                        "scores": stable_seed(r["image_id"], "scores"),
                        "corrupt": stable_seed(r["image_id"], rate, "corrupt"),
                        "spurious": stable_seed(r["image_id"], "spurious"),
                    }
                    res = corrupt(gt, rate, etype, band, pools, cands, iou_thr, seeds)
                    res["image_id"] = r["image_id"]
                    res["domain"] = d
                    res["rate"] = rate
                    res["swap_label"] = pools.swap_label
                    res["pool_sources"] = {"tp": tp_src, "fp": fp_src}
                    f.write(json.dumps(res) + "\n")
                    n += 1
        print(f"{d}: {n} tool outputs; pools tp={tp_src}({len(tp)}) fp={fp_src}({len(fp)}); swaps={ {k: v['label'] for k, v in swaps.items()} }")
        s = stats["domains"][d]
        print(f"   GDINO@{stats['box_threshold']}: recall={s['recall']:.2f} precision={s['precision'] if s['precision'] is None else round(s['precision'], 2)} TP={s['n_tp']} FP={s['n_fp']}")
    (rdir / "swap_labels.json").write_text(json.dumps(all_swaps, indent=1))


def load_tool_outputs(domain: str) -> dict[tuple[str, float], dict]:
    p = results_dir() / "tool_outputs" / f"{domain}.jsonl"
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        out[(rec["image_id"], round(rec["rate"], 4))] = rec
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="*", default=["coco", "aerial", "industrial"])
    ap.add_argument("--limit", type=int, default=None, help="first N manifest images only (local test)")
    a = ap.parse_args()
    build(a.domains, a.limit)
