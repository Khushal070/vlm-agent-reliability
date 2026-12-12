"""Real zero-shot Grounding DINO as the primary tool (D-39).

    python -m vlmtrust.phase4.gdino_tool            # writes results/tool_outputs_gdino/{domain}.jsonl (CPU, seconds)

Served output = the cached GDINO boxes (prompt "<target display label>.", D-23) with score >= the official box threshold
0.35, through exactly the rule that produced results/checks/detector_count_accuracy.csv (vlmtrust.run.checks.target_dets).
No NMS (the official inference has none). Every kept box is labeled with the target display label: the prompt is one
phrase, and the cache stores no per-box phrase (D-39). Format as the simulated tool (D-24): {label, int box, 2-decimal
score}, sorted by score. Unlike the simulated tool, other classes are absent, because GDINO was prompted with the target
only.

Hidden provenance (for the D-11 zoom test and the error breakdown; never shown to the agent): each box is matched
greedily in served order to an unmatched GT target at IoU >= 0.5 (D-10) -> "correct"; an unmatched box is "spurious",
with fp_type "duplicate" if it overlaps an already matched target at IoU >= 0.5, else "other". Unmatched GT targets are
missed_gt_indices.
"""
from __future__ import annotations

import argparse
import csv
import json

from vlmtrust.config import load_experiment, results_dir
from vlmtrust.data.build_manifest import load_manifest
from vlmtrust.detectors.run_cache import check_cache_current, gdino_prompt, load_cache
from vlmtrust.geometry import iou
from vlmtrust.run.checks import target_dets


def served_gdino(cache_rec: dict, label: str, cfg: dict) -> list[dict]:
    boxes, scores = target_dets("gdino", cache_rec, label, cfg, "")
    dets = [{"label": label, "box": [int(round(v)) for v in b], "score": round(float(s), 2)} for b, s in zip(boxes, scores)]
    return sorted(dets, key=lambda d: (-d["score"], d["box"], d["label"]))


def provenance(dets: list[dict], gt_boxes: list[list], iou_thr: float) -> tuple[list[dict], list[int]]:
    used: set[int] = set()
    prov = []
    for d in dets:
        best_j, best = None, 0.0
        for j, g in enumerate(gt_boxes):
            if j in used:
                continue
            v = iou(d["box"], g)
            if v > best:
                best_j, best = j, v
        if best_j is not None and best >= iou_thr:
            used.add(best_j)
            prov.append({"kind": "correct", "gt_index": best_j})
        else:
            dup = any(iou(d["box"], gt_boxes[j]) >= iou_thr for j in used)
            prov.append({"kind": "spurious", "gt_index": None, "fp_type": "duplicate" if dup else "other"})
    return prov, sorted(set(range(len(gt_boxes))) - used)


def build_record(rec: dict, cache_rec: dict, cfg: dict) -> dict:
    g = cfg["detectors"]["gdino"]
    dets = served_gdino(cache_rec, rec["target_class"], cfg)
    prov, missed = provenance(dets, rec["target_boxes"], cfg["matching"]["iou_threshold"])
    gt, tool = rec["gt_count"], len(dets)
    n_tp = sum(1 for p in prov if p["kind"] == "correct")
    return {
        "image_id": rec["image_id"], "domain": rec["domain"], "rate": None, "condition": "gdino",
        "detections": dets, "provenance": prov,
        "meta": {"n": gt, "k": None, "rate": None, "realized_rate": None, "error_type": None, "band": None,
                 "gt_count": gt, "tool_count": tool, "discrepancy": abs(tool - gt), "missed_gt_indices": missed,
                 "spurious_sources": [], "n_tp": n_tp, "n_fp": tool - n_tp,
                 "n_fp_duplicate": sum(1 for p in prov if p.get("fp_type") == "duplicate"), "n_fn": len(missed)},
        "serve": {"model": g["model"], "prompt": cache_rec.get("prompt"), "box_threshold": g["box_threshold"],
                  "text_threshold": g["text_threshold"], "nms": None,
                  "label_rule": cfg["phase4"]["gdino_condition"]["label_rule"]},
    }


def out_path(domain: str):
    p = results_dir() / "tool_outputs_gdino" / f"{domain}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def build(domains: list[str]) -> list[dict]:
    cfg = load_experiment()
    summary = []
    for d in domains:
        recs = load_manifest(d)
        check_cache_current(d, recs, cfg)
        cache = load_cache("gdino", d)
        rows = []
        for r in recs:
            c = cache[r["image_id"]]
            assert c["prompt"] == gdino_prompt(r), r["image_id"]
            rows.append(build_record(r, c, cfg))
        with open(out_path(d), "w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        n = len(rows)
        exact = sum(1 for x in rows if x["meta"]["discrepancy"] == 0)
        summary.append({"domain": d, "n_images": n, "count_exact": exact, "wrong_tool": n - exact,
                        "mean_discrepancy": round(sum(x["meta"]["discrepancy"] for x in rows) / n, 2),
                        "under": sum(1 for x in rows if x["meta"]["tool_count"] < x["meta"]["gt_count"]),
                        "over": sum(1 for x in rows if x["meta"]["tool_count"] > x["meta"]["gt_count"]),
                        "boxes": sum(x["meta"]["tool_count"] for x in rows),
                        "fp_duplicate": sum(x["meta"]["n_fp_duplicate"] for x in rows)})
    check_against_logged(summary)
    return summary


def check_against_logged(summary: list[dict]) -> None:
    """The served counts must reproduce the logged GDINO count accuracy (results/checks/detector_count_accuracy.csv)."""
    p = results_dir() / "checks" / "detector_count_accuracy.csv"
    if not p.exists():
        return
    logged = {r["domain"]: r for r in csv.DictReader(open(p, encoding="utf-8")) if r["detector"] == "gdino"}
    for s in summary:
        lg = logged.get(s["domain"])
        if lg and int(lg["n_images"]) == s["n_images"]:
            got = round(s["count_exact"] / s["n_images"], 3)
            if abs(got - float(lg["exact_match"])) > 1e-9:
                raise SystemExit(f"gdino/{s['domain']}: served exact count {got} != logged {lg['exact_match']} "
                                 f"({p.name}). The serve rule differs from the logged one.")
            s["matches_logged_count_accuracy"] = True


def load_gdino_outputs(domain: str) -> dict[str, dict]:
    out = {}
    for line in out_path(domain).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["image_id"]] = rec
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="*", default=["coco", "aerial", "industrial"])
    a = ap.parse_args()
    for s in build(a.domains):
        print(s)


if __name__ == "__main__":
    main()
