"""Held-out images for the OWLv2 threshold calibration (D-29). No image of any current manifest is ever used.

    python -m vlmtrust.detectors.calibration_set                 # laptop: select, prepare images, write manifests
    python -m vlmtrust.detectors.calibration_set --prepare-only  # Colab: re-create the images (pixel hashes checked)

Writes manifests/calibration/{domain}.jsonl (+ selection_report.json). Same record format as the study manifests, plus
    calib_status       "ok" = passes exactly the manifest filters (2-20 targets, no target box < 32^2 px at original
                       resolution, no excluded cap class); otherwise the failing rule(s)
    target_areas_orig  w*h of every target box at original resolution (for aerial option 1, see D-29)

Selection, per domain, from every split of the domain's dataset, after removing every manifest image:
    COCO        qualifying images per class (person, car, boat), val2017 first, then train2017 (val2017 has no unused
                qualifying boat image), each split in a seeded order; round-robin over the classes, one class per image.
    industrial  qualifying tube images, splits test -> valid -> train, each in a seeded order.
    aerial      no unused image passes the filters (all 46 are in the manifest), so EVERY non-manifest aerial-airport
                image is written with its calib_status; which of them calibrate the aerial threshold is the open
                decision in D-29.
Seeds: stable_seed("calibration", domain, class or split), independent of the manifest seeds.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict

from vlmtrust.config import MANIFEST_DIR, data_dir, load_experiment, stable_seed
from vlmtrust.data import coco as coco_io
from vlmtrust.data import rf100
from vlmtrust.data.build_manifest import (_make_record, _round_robin, load_manifest, norm_label, prepare_images,
                                          target_status)

CALIB_DIR = MANIFEST_DIR / "calibration"
DOMAINS = ("coco", "aerial", "industrial")


def manifest_ids() -> set[str]:
    """Every image id in every current study manifest (never used for calibration)."""
    return {r["image_id"] for d in DOMAINS if (MANIFEST_DIR / f"{d}.jsonl").exists() for r in load_manifest(d)}


def _status(n: int, size_status: str, cfg: dict) -> str:
    lo, hi = cfg["targets_per_image"]["min"], cfg["targets_per_image"]["max"]
    parts = [] if lo <= n <= hi else ["count_out_of_range"]
    if size_status != "ok":
        parts.append(size_status)
    return "+".join(parts) or "ok"


def _areas(anns: list[dict]) -> list[float]:
    return [round(a["bbox"][2] * a["bbox"][3], 1) for a in anns]


def select_coco(cfg: dict, n_total: int, exclude: set[str]) -> tuple[list[dict], dict]:
    d = cfg["domains"]["coco"]
    lo, hi = cfg["targets_per_image"]["min"], cfg["targets_per_image"]["max"]
    raw = data_dir() / "raw"
    per_class: dict[str, list[tuple[str, int]]] = {c: [] for c in d["classes"]}
    splits, pools = {}, {}
    for split, data in (("val2017", coco_io.load_val(raw)), ("train2017", coco_io.load_train(raw))):
        cats = {c["id"]: c["name"] for c in data["categories"]}
        name2id = {v: k for k, v in cats.items()}
        imgs = {im["id"]: im for im in data["images"]}
        anns_by_img = defaultdict(list)
        for a in data["annotations"]:
            anns_by_img[a["image_id"]].append(a)
        splits[split] = (cats, imgs, anns_by_img)
        for cls in d["classes"]:
            cid = name2id[cls]
            q = []
            for iid, anns in anns_by_img.items():
                mine = [a for a in anns if a["category_id"] == cid]
                if any(a.get("iscrowd", 0) for a in mine) or not lo <= len(mine) <= hi:
                    continue
                if f"coco-{split}-{iid}" in exclude:
                    continue
                others = {norm_label(cats[a["category_id"]]) for a in anns if a["category_id"] != cid}
                if target_status(mine, others, cfg, d) == "ok":
                    q.append(iid)
            q.sort()
            random.Random(stable_seed("calibration", "coco", cls, split)).shuffle(q)
            per_class[cls] += [(split, i) for i in q]
            pools[f"{cls}/{split}"] = len(q)
    picked = _round_robin(per_class, d["classes"], n_total)
    recs = []
    for rank, (cls, (split, iid)) in enumerate(picked):
        cats, imgs, anns_by_img = splits[split]
        im = imgs[iid]
        r = _make_record("coco", f"coco_{split}", split, iid, im["file_name"], im["width"], im["height"], cls,
                         d["plurals"][cls], anns_by_img[iid], cats, cfg, d)
        r["url"] = coco_io.SPLIT_IMG_URL.format(split=split, file_name=im["file_name"])
        r["calib_status"] = "ok"
        r["target_areas_orig"] = _areas([a for a in anns_by_img[iid] if norm_label(cats[a["category_id"]]) == cls
                                         and not a.get("iscrowd", 0)])
        r["rank"] = rank
        recs.append(r)
    return recs, {"pools_after_filters_and_exclusion": pools,
                  "selected_by_class": dict(Counter(r["target_class"] for r in recs)),
                  "selected_by_split": dict(Counter(r["split"] for r in recs))}


def select_rf100(cfg: dict, domain: str, n_total: int | None, exclude: set[str], strict: bool) -> tuple[list[dict], dict]:
    """strict=True: only images passing the manifest filters (industrial). strict=False: every non-manifest image with
    at least one target, each with its calib_status (aerial)."""
    d = cfg["domains"][domain]
    name, target = d["dataset"], d["target_class"]
    ann_root = data_dir() / "raw" / "rf100vl_ann" / name
    rf100.stream_annotations(name, ann_root)
    out, status_counts = [], Counter()
    for split in d["splits"]:
        coco = rf100.load_split(ann_root / split / "_annotations.coco.json")
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        anns_by_img = defaultdict(list)
        for a in coco["annotations"]:
            anns_by_img[a["image_id"]].append(a)
        imgs = sorted(coco["images"], key=lambda im: im["id"])
        random.Random(stable_seed("calibration", domain, split)).shuffle(imgs)
        for im in imgs:
            iid = f"{domain}-{split}-{im['id']}"
            if iid in exclude:
                status_counts[f"{split}:in_manifest"] += 1
                continue
            anns = anns_by_img[im["id"]]
            mine = [a for a in anns if norm_label(cats[a["category_id"]]) == target]
            if not mine or any(a.get("iscrowd", 0) for a in mine):  # same crowd rule as the manifests
                status_counts[f"{split}:no_countable_target"] += 1
                continue
            others = {norm_label(cats[a["category_id"]]) for a in anns} - {target}
            st = _status(len(mine), target_status(mine, others, cfg, d), cfg)
            status_counts[f"{split}:{st}"] += 1
            if strict and st != "ok":
                continue
            if "excluded_class" in st:
                continue  # an excluded class would make the target label ambiguous (D-06b); never usable
            r = _make_record(domain, f"rf100vl/{name}", split, im["id"], f"{name}/{split}/{im['file_name']}",
                             im["width"], im["height"], target, d["plural"], anns, cats, cfg, d)
            r["tar"] = f"{name}.tar"
            r["calib_status"] = st
            r["target_areas_orig"] = _areas(mine)
            out.append(r)
    if n_total is not None:
        out = out[:n_total]
    for rank, r in enumerate(out):
        r["rank"] = rank
    return out, {"status_counts": dict(sorted(status_counts.items())),
                 "selected_n": len(out), "selected_by_split": dict(Counter(r["split"] for r in out)),
                 "selected_by_status": dict(Counter(r["calib_status"] for r in out))}


def load_calibration(domain: str) -> list[dict]:
    p = CALIB_DIR / f"{domain}.jsonl"
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def write(domain: str, recs: list[dict]) -> None:
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    with open(CALIB_DIR / f"{domain}.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="*", default=list(DOMAINS))
    ap.add_argument("--prepare-only", action="store_true", help="Colab: re-create calibration images, check hashes")
    a = ap.parse_args()
    if a.prepare_only:
        bad = 0
        for d in a.domains:
            recs = load_calibration(d)
            bad += prepare_images(recs, verify=True)
            print(f"calibration/{d}: {len(recs)} images ready")
        if bad:
            raise SystemExit(f"{bad} calibration images differ from their recorded pixel hash")
        return
    cfg = load_experiment()
    n_cal = cfg["detectors"]["owlv2"]["calibration"]["images_per_domain"]
    exclude = manifest_ids()
    report = {"n_manifest_images_excluded": len(exclude), "images_per_domain_target": n_cal, "domains": {}}
    for d in a.domains:
        if d == "coco":
            recs, rep = select_coco(cfg, n_cal, exclude)
        elif d == "industrial":
            recs, rep = select_rf100(cfg, d, n_cal, exclude, strict=True)
        else:
            recs, rep = select_rf100(cfg, d, None, exclude, strict=False)
        assert not ({r["image_id"] for r in recs} & exclude), "calibration image found in a manifest"
        prepare_images(recs, verify=False)  # sets pixel_sha256
        write(d, recs)
        rep["n_ok"] = sum(1 for r in recs if r["calib_status"] == "ok")
        report["domains"][d] = rep
        print(f"calibration/{d}: {len(recs)} images written ({rep['n_ok']} pass the manifest filters) {rep}")
    (CALIB_DIR / "selection_report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
