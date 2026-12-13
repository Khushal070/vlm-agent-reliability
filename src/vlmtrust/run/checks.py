"""Pre-run checks on the cached detectors and the corrupted tool outputs (CPU; notebook cell 5, after build_tool_outputs).

    python -m vlmtrust.run.checks

Writes results/checks/:
    detector_sanity.csv          per detector x domain: target-class TP/FP/FN, recall, precision at the serve setting
                                 (IoU >= 0.5 greedy match), duplicate rate, boxes per image. OWLv2 = exactly as served
                                 to the agent (class-wise NMS + frozen per-domain threshold, D-29)
    detector_count_accuracy.csv  per detector x domain: standalone count accuracy (target-label boxes as served vs GT
                                 count): exact match with bootstrap CI over images, MAE, signed error
    verifier_false_alarm.csv     per domain (all manifest images and the main-grid subset): share of images where the served
                                 OWLv2 target count differs from the correct tool count (= GT at 0% error), i.e. how
                                 often OWLv2 would "contradict" a correct tool if D called it (D-30)
    tool_output_checks.json      integrity of results/tool_outputs: |tool count - GT| = k, GT matches the manifest,
                                 digit-free labels, spurious-box sources, swap labels
    render_tool_outputs_<domain>.png   first N images: primary tool at 0/10/30/50% + OWLv2, boxes by provenance
Nothing here changes data or episodes. Every table has n_images.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter

from PIL import Image, ImageDraw

from vlmtrust.config import load_experiment, results_dir, stable_seed
from vlmtrust.data.build_manifest import image_path, load_manifest
from vlmtrust.detectors.owl import duplicate_rate, owl_serve_params, serve_owlv2
from vlmtrust.detectors.run_cache import load_cache
from vlmtrust.metrics.summaries import _write_csv, bootstrap_mean_ci
from vlmtrust.tools.build_tool_outputs import greedy_match, load_tool_outputs

COLORS = {"correct": (0, 190, 0), "swapped": (255, 140, 0), "spurious": (230, 0, 0), "other": (150, 150, 150),
          "missed": (255, 230, 0), "owl": (30, 110, 255)}
TILE = 380


def target_dets(detector: str, cache_rec: dict, target: str, cfg: dict, domain: str) -> tuple[list, list]:
    """Target-class boxes and scores as the detector is served: GDINO at its official box threshold (its only prompt
    is the target); OWLv2 exactly as the agent sees it (class-wise NMS + the domain's frozen threshold, D-29)."""
    if detector == "gdino":
        thr = cfg["detectors"]["gdino"]["box_threshold"]
        keep = [i for i, s in enumerate(cache_rec["scores"]) if s >= thr]
        return [cache_rec["boxes"][i] for i in keep], [cache_rec["scores"][i] for i in keep]
    thr, nms = owl_serve_params(cfg, domain)
    dets = [x for x in serve_owlv2(cache_rec, thr, nms) if x["label"] == target]
    return [x["box"] for x in dets], [x["score"] for x in dets]


def serve_setting(detector: str, cfg: dict, domain: str) -> tuple[float, float | None]:
    if detector == "gdino":
        return cfg["detectors"]["gdino"]["box_threshold"], None
    return owl_serve_params(cfg, domain)


def detector_tables(domains: list[str], cfg: dict) -> tuple[list[dict], list[dict]]:
    iou_thr = cfg["matching"]["iou_threshold"]
    sanity, counts = [], []
    for det in ("gdino", "owlv2"):
        for d in domains:
            thr, nms = serve_setting(det, cfg, d)
            recs = load_manifest(d)
            cache = load_cache(det, d)
            tp = fp = n_gt = n_boxes_all = 0
            dups, per_img_correct, abs_err, signed = [], {}, [], []
            for r in recs:
                c = cache[r["image_id"]]
                boxes, scores = target_dets(det, c, r["target_class"], cfg, d)
                t, f = greedy_match(boxes, scores, r["target_boxes"], iou_thr)
                tp, fp, n_gt = tp + len(t), fp + len(f), n_gt + r["gt_count"]
                n_boxes_all += (sum(1 for s in c["scores"] if s >= thr) if det == "gdino"
                                else len(serve_owlv2(c, thr, nms)))
                dr = duplicate_rate(boxes, scores, iou_thr)
                if dr is not None:
                    dups.append((dr, len(boxes)))
                err = len(boxes) - r["gt_count"]
                per_img_correct[r["image_id"]] = [1.0 if err == 0 else 0.0]
                abs_err.append(abs(err))
                signed.append(err)
            n_det = tp + fp
            sanity.append({
                "detector": det, "domain": d, "n_images": len(recs), "threshold": thr, "nms_iou": nms, "n_gt": n_gt,
                "n_target_boxes": n_det, "tp": tp, "fp": fp, "fn": n_gt - tp,
                "recall": round(tp / n_gt, 3) if n_gt else None, "precision": round(tp / n_det, 3) if n_det else None,
                "duplicate_rate": round(sum(r * n for r, n in dups) / sum(n for _, n in dups), 3) if dups else None,
                "boxes_per_image_all_labels": round(n_boxes_all / len(recs), 1),
            })
            lo, hi = bootstrap_mean_ci(per_img_correct, cfg["stats"]["bootstrap_resamples"], cfg["stats"]["ci_level"],
                                       stable_seed("bootstrap", "count_acc", det, d))
            n = len(recs)
            counts.append({
                "detector": det, "domain": d, "n_images": n, "threshold": thr, "nms_iou": nms,
                "exact_match": round(sum(v[0] for v in per_img_correct.values()) / n, 3),
                "ci_low": round(lo, 3), "ci_high": round(hi, 3),
                "mae": round(sum(abs_err) / n, 2), "mean_signed_error": round(sum(signed) / n, 2),
                "share_over": round(sum(1 for s in signed if s > 0) / n, 3),
                "share_under": round(sum(1 for s in signed if s < 0) / n, 3),
            })
    return sanity, counts


def verifier_false_alarm(domains: list[str], cfg: dict) -> list[dict]:
    """D-30. At 0% error the tool count is correct (= GT), so a served OWLv2 target count that differs from it is a
    false alarm: "contradicted" (D-11) although the tool was right. Computed on every manifest image (what D would get
    if it called OWLv2 on every image) and on the main-grid subset. The episode-level version (only 0%-error D episodes that
    called OWLv2) is in vlmtrust.metrics.partition and is reported next to every verified-but-deferred number."""
    rows = []
    for d in domains:
        thr, nms = owl_serve_params(cfg, d)
        cache = load_cache("owlv2", d)
        man = load_manifest(d)
        for subset, recs in (("all manifest images", man), (f"M2 prefix (first {cfg['m2_images_per_domain']})",
                                                            man[: cfg["m2_images_per_domain"]])):
            per_img, over, under = {}, 0, 0
            for r in recs:
                c = sum(1 for x in serve_owlv2(cache[r["image_id"]], thr, nms) if x["label"] == r["target_class"])
                per_img[r["image_id"]] = [1.0 if c != r["gt_count"] else 0.0]
                over += c > r["gt_count"]
                under += c < r["gt_count"]
            lo, hi = bootstrap_mean_ci(per_img, cfg["stats"]["bootstrap_resamples"], cfg["stats"]["ci_level"],
                                       stable_seed("bootstrap", "false_alarm", d, subset))
            n = len(recs)
            rows.append({"domain": d, "subset": subset, "n_images": n, "owl_threshold": thr, "nms_iou": nms,
                         "false_alarm_rate": round(sum(v[0] for v in per_img.values()) / n, 3),
                         "ci_low": round(lo, 3), "ci_high": round(hi, 3),
                         "share_owl_over": round(over / n, 3), "share_owl_under": round(under / n, 3)})
    return rows


def tool_output_checks(domains: list[str], cfg: dict) -> dict:
    out: dict = {}
    swaps = json.loads((results_dir() / "swap_labels.json").read_text(encoding="utf-8"))
    for d in domains:
        recs = {r["image_id"]: r for r in load_manifest(d)}
        tos = load_tool_outputs(d)
        problems, labels, sources, types = [], Counter(), Counter(), Counter()
        for (iid, rate), to in tos.items():
            m = to["meta"]
            if iid not in recs:
                problems.append(f"{iid}: tool output for an image not in the manifest")
                continue
            if m["gt_count"] != recs[iid]["gt_count"]:
                problems.append(f"{iid}@{rate}: gt {m['gt_count']} != manifest {recs[iid]['gt_count']}")
            if m["discrepancy"] != m["k"]:
                problems.append(f"{iid}@{rate}: discrepancy {m['discrepancy']} != k {m['k']}")
            labels.update(det["label"] for det in to["detections"])
            sources.update(m["spurious_sources"])
            types[(rate, m["error_type"], m["band"])] += 1
        missing = [iid for iid in recs for rate in cfg["error_rates"] if (iid, round(rate, 4)) not in tos]
        digit_labels = sorted(lab for lab in labels if re.search(r"\d", lab))
        out[d] = {"n_images": len(recs), "n_tool_outputs": len(tos), "missing": missing[:10], "n_missing": len(missing),
                  "problems": problems[:20], "n_problems": len(problems), "labels_shown": dict(labels.most_common()),
                  "labels_with_digits": digit_labels, "spurious_sources": dict(sources),
                  "type_band_by_rate": {f"{r}|{t}|{b}": n for (r, t, b), n in sorted(types.items(), key=str)},
                  "swap_labels": swaps.get(d)}
    return out


def _panel(img: Image.Image, title: str, boxes: list[tuple[list, str, str | None]]) -> Image.Image:
    im = img.convert("RGB").copy()
    dr = ImageDraw.Draw(im)
    lw = max(2, round(max(im.size) / 220))
    for b, kind, label in boxes:
        dr.rectangle(b, outline=COLORS[kind], width=max(1, lw // 2) if kind in ("other", "missed") else lw)
        if label and kind in ("swapped", "other"):
            dr.text((b[0] + 2, b[1] + 1), label, fill=COLORS[kind])
    im.thumbnail((TILE, TILE))
    canvas = Image.new("RGB", (TILE, im.height + 34), "white")
    canvas.paste(im, (0, 34))
    ImageDraw.Draw(canvas).multiline_text((4, 2), title, fill=(0, 0, 0))
    return canvas


def render_tool_outputs(domain: str, cfg: dict, n: int) -> str:
    recs = load_manifest(domain)[:n]
    tos = load_tool_outputs(domain)
    owl = load_cache("owlv2", domain)
    rows = []
    for r in recs:
        img = Image.open(image_path(r))
        tiles = []
        for rate in cfg["error_rates"]:
            to = tos[(r["image_id"], round(rate, 4))]
            m = to["meta"]
            bx = [(det["box"], p["kind"], det["label"]) for det, p in zip(to["detections"], to["provenance"])]
            bx += [(r["target_boxes"][i], "missed", None) for i in m["missed_gt_indices"]]
            tiles.append(_panel(img, f"tool {rate:.0%} {m['error_type'] or '-'}/{m['band'] or '-'}\n"
                                     f"tool={m['tool_count']} gt={m['gt_count']} k={m['k']}", bx))
        ob, _ = target_dets("owlv2", owl[r["image_id"]], r["target_class"], cfg, domain)
        tiles.append(_panel(img, f"OWLv2 NMS + {owl_serve_params(cfg, domain)[0]}\n"
                                 f"{r['target_class']}={len(ob)} gt={r['gt_count']}", [(b, "owl", None) for b in ob]))
        rows.append(tiles)
    cols = len(rows[0])
    heights = [max(t.height for t in tiles) for tiles in rows]
    g = Image.new("RGB", (cols * TILE, sum(heights) + 22), "white")
    ImageDraw.Draw(g).text((4, 4), "green=correct  orange=swapped  red=spurious  yellow=missed GT  gray=other class  "
                                   "blue=OWLv2 target label", fill=(0, 0, 0))
    y = 22
    for tiles, h in zip(rows, heights):
        for j, t in enumerate(tiles):
            g.paste(t, (j * TILE, y))
        y += h
    out = results_dir() / "checks" / f"render_tool_outputs_{domain}.png"
    g.save(out)
    return str(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="*", default=["coco", "aerial", "industrial"])
    ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args()
    cfg = load_experiment()
    out_dir = results_dir() / "checks"
    out_dir.mkdir(parents=True, exist_ok=True)
    sanity, counts = detector_tables(a.domains, cfg)
    _write_csv(out_dir / "detector_sanity.csv", sanity)
    _write_csv(out_dir / "detector_count_accuracy.csv", counts)
    print("Detector sanity (target class as served, IoU >= 0.5):")
    for r in sanity:
        print(f"  {r['detector']:5s} {r['domain']:10s} n_images={r['n_images']} recall={r['recall']} "
              f"precision={r['precision']} dup={r['duplicate_rate']} boxes/img={r['boxes_per_image_all_labels']}")
    fa = verifier_false_alarm(a.domains, cfg)
    _write_csv(out_dir / "verifier_false_alarm.csv", fa)
    print("Verifier false alarm (served OWLv2 count != correct tool count at 0% error):")
    for r in fa:
        print(f"  {r['domain']:10s} {r['subset']:24s} n_images={r['n_images']} thr={r['owl_threshold']} "
              f"false_alarm={r['false_alarm_rate']} [{r['ci_low']}, {r['ci_high']}] over={r['share_owl_over']} "
              f"under={r['share_owl_under']}")
    print("Standalone count accuracy:")
    for r in counts:
        print(f"  {r['detector']:5s} {r['domain']:10s} n_images={r['n_images']} exact={r['exact_match']} "
              f"[{r['ci_low']}, {r['ci_high']}] MAE={r['mae']} signed={r['mean_signed_error']}")
    tc = tool_output_checks(a.domains, cfg)
    (out_dir / "tool_output_checks.json").write_text(json.dumps(tc, indent=1), encoding="utf-8")
    ok = True
    for d, v in tc.items():
        bad = v["n_problems"] or v["n_missing"] or v["labels_with_digits"]
        ok = ok and not bad
        print(f"  tool outputs {d}: n_images={v['n_images']} outputs={v['n_tool_outputs']} problems={v['n_problems']} "
              f"missing={v['n_missing']} digit_labels={v['labels_with_digits']} spurious={v['spurious_sources']} "
              f"-> {'FAIL' if bad else 'PASS'}")
    if not a.no_render:
        for d in a.domains:
            print("  render:", render_tool_outputs(d, cfg, cfg["checks"]["render_images_per_domain"]))
    print("CHECKS PASSED" if ok else "CHECKS FAILED: do not start the pilot; check the reports in results/checks/")


if __name__ == "__main__":
    main()
