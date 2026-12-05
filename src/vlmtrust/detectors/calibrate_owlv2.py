"""OWLv2 threshold calibration on held-out images (D-29). CPU only, from cached outputs.

    python -m vlmtrust.detectors.calibrate_owlv2

Inputs : manifests/calibration/{domain}.jsonl, results/detector_cache/owlv2_calib_{domain}.jsonl (notebook cell 4c),
         results/detector_cache/owlv2_{domain}.jsonl (manifest images, evaluation only), results/pilot/familiarity.csv
Outputs: results/owlv2_calibration/
    sweep_{domain}.csv     every grid threshold on the CALIBRATION images: exact match, MAE, signed error
    chosen.json            frozen threshold per domain, its tie set and the tied interval it came from, grid, n
    before_after.csv       before (doc default 0.1, no NMS) vs after (NMS + chosen threshold), on the calibration images
                           and on the manifest images (evaluation only, never used for choosing), each with n_images
                           and the pilot no-tool VLM accuracy; flag_below_vlm marks an "after" row whose OWLv2 exact
                           accuracy is below the VLM alone, on either set (the user decides what happens then).
                           "after" rows are also given on the pilot prefix (the same images the VLM's no-tool accuracy
                           comes from, so the flag compares like with like) and on the M2 prefix (evaluation only)
Choosing (user rule, Dec 5): grid = 0.01 .. highest target-label score after NMS in the domain's calibration images, step
0.01; maximize exact count accuracy; ties -> lower MAE; remaining ties -> the middle of the largest contiguous run of
tied grid thresholds (user, Dec 5; D-29).
Manifest images are evaluated only at the chosen and the before setting: there is no manifest sweep to peek at.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Optional

from vlmtrust.config import load_experiment, results_dir, stable_seed
from vlmtrust.data.build_manifest import load_manifest
from vlmtrust.detectors.owl import after_nms, duplicate_rate, to_served
from vlmtrust.detectors.run_cache import load_cache
from vlmtrust.geometry import iou

AERIAL_OPTIONS = ("ignore_small", "transfer", "doc_default")


def count_at(kept: list[tuple], threshold: float, target: str, ignore_boxes: Optional[list] = None,
             iou_thr: float = 0.5) -> int:
    """Target-label boxes served at `threshold`. ignore_boxes (aerial option 1): GT boxes below the small-object area;
    a served target box matched to one of them (greedy by score, IoU >= iou_thr) is not counted (COCO area-range
    evaluation: detections matched to ignored GT are ignored)."""
    dets = [d for d in to_served(kept, threshold) if d["label"] == target]
    if not ignore_boxes:
        return len(dets)
    used, n = set(), 0
    for d in dets:  # to_served is sorted by score
        best, best_j = 0.0, None
        for j, g in enumerate(ignore_boxes):
            if j not in used:
                v = iou(d["box"], g)
                if v > best:
                    best, best_j = v, j
        if best_j is not None and best >= iou_thr:
            used.add(best_j)
        else:
            n += 1
    return n


def grid(max_score: float, step: float) -> list[float]:
    n = int(round(max_score / step, 6))
    return [round(i * step, 2) for i in range(1, n + 1)]


def sweep(items: list[dict], thresholds: list[float]) -> list[dict]:
    """items: {"kept", "target", "gt", "ignore"} per calibration image."""
    rows = []
    for t in thresholds:
        errs = [count_at(it["kept"], t, it["target"], it.get("ignore")) - it["gt"] for it in items]
        n = len(errs)
        rows.append({"threshold": t, "n_images": n, "exact": sum(e == 0 for e in errs) / n,
                     "mae": sum(abs(e) for e in errs) / n, "mean_signed_error": sum(errs) / n})
    return rows


def choose(rows: list[dict]) -> tuple[float, list[float], list[float]]:
    """Max exact accuracy; ties -> lower MAE; remaining ties -> the middle of the largest contiguous tied interval
    (user rule, Dec 5, D-29). rows = one per grid threshold (sweep output), so "contiguous" = adjacent grid points with
    no untied grid point between them. Even-length interval -> the upper of the two middle points; two intervals of the
    same length -> the higher one (both: fewer boxes, the user's stated reason; D-29).
    Returns (threshold, tie set, the interval it was taken from)."""
    rows = sorted(rows, key=lambda r: r["threshold"])
    best = max(r["exact"] for r in rows)
    best_mae = min(r["mae"] for r in rows if r["exact"] == best)
    tied = [r["exact"] == best and r["mae"] == best_mae for r in rows]
    runs: list[list[float]] = []
    prev = False
    for r, t in zip(rows, tied):
        if t:
            if not prev:
                runs.append([])
            runs[-1].append(r["threshold"])
        prev = t
    longest = max(len(x) for x in runs)
    run = [x for x in runs if len(x) == longest][-1]
    return run[len(run) // 2], [t for x in runs for t in x], run


def small_gt_boxes(rec: dict, min_area: float) -> list:
    return [b for b, a in zip(rec["target_boxes"], rec["target_areas_orig"]) if a < min_area]


def ignore_small_recs(recs: list[dict], cfg: dict) -> list[dict]:
    """Aerial option 1 set (D-29): every manifest filter except the small-object rule. The image has 2-20 airplanes
    (status small_target, i.e. it failed only the small-object rule) AND 2-20 of them at >= min_target_box_area, the
    ones that are counted; the smaller ones become ignore regions. 64 of the 287 non-manifest aerial images."""
    lo, hi, min_area = cfg["targets_per_image"]["min"], cfg["targets_per_image"]["max"], cfg["min_target_box_area"]
    return [r for r in recs if r["calib_status"] == "small_target"
            and lo <= sum(a >= min_area for a in r["target_areas_orig"]) <= hi]


def items_for(recs: list[dict], cache: dict, nms_iou: float, ignore_small_area: Optional[float] = None) -> list[dict]:
    out = []
    for r in recs:
        it = {"image_id": r["image_id"], "kept": after_nms(cache[r["image_id"]], nms_iou), "target": r["target_class"],
              "gt": r["gt_count"]}
        if ignore_small_area is not None:
            ign = small_gt_boxes(r, ignore_small_area)
            it["ignore"] = ign
            it["gt"] = r["gt_count"] - len(ign)
        out.append(it)
    return out


def calib_cache(domain: str, recs: list[dict], cfg: dict) -> dict:
    """The calibration OWLv2 cache, after checking that every image has an entry made with the current vocabulary."""
    from vlmtrust.detectors.run_cache import domain_vocabulary

    cache = load_cache("owlv2_calib", domain)
    vocab = domain_vocabulary(domain, cfg)
    bad = [r["image_id"] for r in recs if r["image_id"] not in cache or cache[r["image_id"]].get("vocab") != vocab]
    if bad:
        raise SystemExit(f"{domain}: {len(bad)} calibration images lack an OWLv2 entry with the current vocabulary "
                         f"(e.g. {bad[:3]}). Run notebook cell 4c.")
    return cache


def max_target_score(items: list[dict]) -> float:
    return max((s for it in items for _, s, lab in it["kept"] if lab == it["target"]), default=0.0)


def evaluate(recs: list[dict], cache: dict, threshold: float, nms_iou: Optional[float], cfg: dict, seed_parts: tuple,
             ignore_small_area: Optional[float] = None) -> dict:
    """Standalone count accuracy of OWLv2 as served at (threshold, nms) on a set of images."""
    from vlmtrust.metrics.summaries import bootstrap_mean_ci

    per_img, abs_e, signed, n_target, n_all, dups = {}, [], [], 0, 0, []
    for r in recs:
        kept = after_nms(cache[r["image_id"]], nms_iou)
        ign = small_gt_boxes(r, ignore_small_area) if ignore_small_area is not None else None
        c = count_at(kept, threshold, r["target_class"], ign)
        gt = r["gt_count"] - (len(ign) if ign else 0)
        e = c - gt
        per_img[r["image_id"]] = [1.0 if e == 0 else 0.0]
        abs_e.append(abs(e))
        signed.append(e)
        served = to_served(kept, threshold)
        tgt = [d for d in served if d["label"] == r["target_class"]]
        n_target += len(tgt)
        n_all += len(served)
        dr = duplicate_rate([d["box"] for d in tgt], [d["score"] for d in tgt], cfg["matching"]["iou_threshold"])
        if dr is not None:
            dups.append((dr, len(tgt)))
    n = len(recs)
    lo, hi = bootstrap_mean_ci(per_img, cfg["stats"]["bootstrap_resamples"], cfg["stats"]["ci_level"],
                               stable_seed("bootstrap", "owl_calibration", *seed_parts))
    return {"n_images": n, "exact": round(sum(v[0] for v in per_img.values()) / n, 3), "ci_low": round(lo, 3),
            "ci_high": round(hi, 3), "mae": round(sum(abs_e) / n, 2), "mean_signed_error": round(sum(signed) / n, 2),
            "target_boxes_per_image": round(n_target / n, 1), "boxes_per_image_all_labels": round(n_all / n, 1),
            "duplicate_rate": round(sum(a * b for a, b in dups) / sum(b for _, b in dups), 3) if dups else None}


def pilot_accuracy() -> dict[str, float]:
    import csv

    p = results_dir() / "pilot" / "familiarity.csv"
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return {r["domain"]: float(r["accuracy"]) for r in csv.DictReader(f)}


def main() -> None:
    from vlmtrust.detectors.calibration_set import load_calibration
    from vlmtrust.metrics.summaries import _write_csv

    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="*", default=["coco", "aerial", "industrial"])
    a = ap.parse_args()
    cfg = load_experiment()
    o = cfg["detectors"]["owlv2"]
    nms, step, before_thr = o["nms_iou"], o["calibration"]["grid_step"], o["doc_default_threshold"]
    min_area = cfg["min_target_box_area"]
    out_dir = results_dir() / "owlv2_calibration"
    out_dir.mkdir(parents=True, exist_ok=True)
    chosen: dict = {"grid_step": step, "nms_iou": nms, "objective": "exact count accuracy; ties: lower MAE; then the "
                    "middle of the largest contiguous tied interval (upper middle if even; higher interval if equal)",
                    "domains": {}}
    calib_items: dict[str, list[dict]] = {}
    for d in a.domains:
        if d == "aerial":
            continue
        recs = [r for r in load_calibration(d) if r["calib_status"] == "ok"]
        items = items_for(recs, calib_cache(d, recs, cfg), nms)
        calib_items[d] = items
        rows = sweep(items, grid(max_target_score(items), step))
        _write_csv(out_dir / f"sweep_{d}.csv", rows)
        thr, ties, run = choose(rows)
        chosen["domains"][d] = {"threshold": thr, "tie_set": ties, "tie_interval": [run[0], run[-1]],
                                "n_calibration_images": len(items),
                                "grid": [rows[0]["threshold"], rows[-1]["threshold"]],
                                "calibration_split_counts": dict(Counter(r["split"] for r in recs))}
    if "aerial" in a.domains:
        chosen["domains"]["aerial"] = aerial(cfg, calib_items, out_dir, nms, step, min_area)
    (out_dir / "chosen.json").write_text(json.dumps(chosen, indent=1) + "\n", encoding="utf-8")

    pilot = pilot_accuracy()
    table = []
    for d in a.domains:
        c = chosen["domains"][d]
        if c.get("threshold") is None:
            print(f"{d}: no frozen threshold ({c.get('status')}); see {out_dir / 'chosen.json'}")
            continue
        if d != "aerial":
            cal_recs, ign = [r for r in load_calibration(d) if r["calib_status"] == "ok"], None
        elif c["option"] == "ignore_small":
            cal_recs, ign = ignore_small_recs(load_calibration(d), cfg), min_area
        else:  # transfer / doc_default: no aerial calibration images; manifest evaluation only
            cal_recs, ign = [], None
        man = load_manifest(d)
        for set_name, recs, cache_name, ig in (("calibration", cal_recs, "owlv2_calib", ign),
                                               ("manifest (evaluation only)", man, "owlv2", None)):
            if not recs:
                continue
            cache = load_cache(cache_name, d)
            for setting, thr, nms_i in (("before: 0.1, no NMS", before_thr, None),
                                        (f"after: NMS {nms} + frozen", c["threshold"], nms)):
                ev = evaluate(recs, cache, thr, nms_i, cfg, (d, set_name, setting), ig)
                row = {"domain": d, "set": set_name, "setting": setting, "threshold": thr,
                       "nms_iou": nms_i, **ev, "pilot_no_tool_accuracy": pilot.get(d)}
                # flag on both sets: aerial under transfer / doc_default has no calibration rows (D-29). A flag only
                # sends the domain to the user with options; it never changes the threshold.
                row["flag_below_vlm"] = (setting.startswith("after") and pilot.get(d) is not None
                                         and ev["exact"] < pilot[d])
                table.append(row)
        # like-for-like with the flag's reference: the pilot measured the VLM on the first pilot_images_per_domain
        # manifest images, so OWLv2 (after) is also reported on exactly those, and on the M2 prefix. Evaluation only.
        cache = load_cache("owlv2", d)
        for set_name, n_pref in ((f"pilot prefix (first {cfg['pilot_images_per_domain']}, evaluation only)",
                                  cfg["pilot_images_per_domain"]),
                                 (f"M2 prefix (first {cfg['m2_images_per_domain']}, evaluation only)",
                                  cfg["m2_images_per_domain"])):
            setting = f"after: NMS {nms} + frozen"
            ev = evaluate(man[:n_pref], cache, c["threshold"], nms, cfg, (d, set_name, setting), None)
            table.append({"domain": d, "set": set_name, "setting": setting, "threshold": c["threshold"],
                          "nms_iou": nms, **ev, "pilot_no_tool_accuracy": pilot.get(d),
                          "flag_below_vlm": pilot.get(d) is not None and ev["exact"] < pilot[d]})
    _write_csv(out_dir / "before_after.csv", table)
    for r in table:
        print(f"  {r['domain']:10s} {r['set']:40s} {r['setting']:22s} thr={r['threshold']} n={r['n_images']} "
              f"exact={r['exact']} [{r['ci_low']}, {r['ci_high']}] MAE={r['mae']} signed={r['mean_signed_error']} "
              f"boxes/img={r['target_boxes_per_image']}/{r['boxes_per_image_all_labels']} dup={r['duplicate_rate']}"
              f"{'  FLAG: below the VLM alone' if r['flag_below_vlm'] else ''}")
    print(f"wrote {out_dir}")


def aerial(cfg: dict, calib_items: dict, out_dir: Path, nms: float, step: float, min_area: float) -> dict:
    """No held-out aerial image passes the manifest filters (D-29). Each candidate option is computed on its own
    calibration data only (never on manifest images); the configured option, if any, gives the frozen threshold."""
    from vlmtrust.detectors.calibration_set import load_calibration
    from vlmtrust.metrics.summaries import _write_csv

    o = cfg["detectors"]["owlv2"]
    option = o["calibration"].get("aerial_option")
    res: dict = {"option": option, "options": {}}
    # option 1: same dataset and filters except the small-object rule; airplanes below 32^2 px are ignore regions
    recs = ignore_small_recs(load_calibration("aerial"), cfg)
    items = items_for(recs, calib_cache("aerial", load_calibration("aerial"), cfg), nms, ignore_small_area=min_area)
    rows = sweep(items, grid(max_target_score(items), step))
    _write_csv(out_dir / "sweep_aerial_ignore_small.csv", rows)
    thr, ties, run = choose(rows)
    best = next(r for r in rows if r["threshold"] == thr)
    res["options"]["ignore_small"] = {"threshold": thr, "tie_set": ties, "tie_interval": [run[0], run[-1]],
                                      "n_calibration_images": len(items),
                                      "calibration_exact": round(best["exact"], 3), "calibration_mae": round(best["mae"], 2)}
    # option 2: transfer, the same objective on the pooled COCO + industrial calibration images (each image once)
    pooled = [it for d in ("coco", "industrial") for it in calib_items.get(d, [])]
    if pooled:
        rows = sweep(pooled, grid(max_target_score(pooled), step))
        _write_csv(out_dir / "sweep_aerial_transfer.csv", rows)
        thr, ties, run = choose(rows)
        res["options"]["transfer"] = {"threshold": thr, "tie_set": ties, "tie_interval": [run[0], run[-1]],
                                      "n_calibration_images": len(pooled)}
    # option 3: documented default, no tuning
    res["options"]["doc_default"] = {"threshold": o["doc_default_threshold"], "n_calibration_images": 0}
    if option is None:
        res.update(threshold=None, status="open decision: set detectors.owlv2.calibration.aerial_option")
    else:
        if option not in AERIAL_OPTIONS:
            raise SystemExit(f"aerial_option must be one of {AERIAL_OPTIONS}")
        res["threshold"] = res["options"][option]["threshold"]
    return res


if __name__ == "__main__":
    main()
