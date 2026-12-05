"""Select images, generate counting questions, pre-resize to the Qwen grid, write manifests.

    python -m vlmtrust.data.build_manifest --domains coco aerial industrial   # laptop: select + write manifests
    python -m vlmtrust.data.build_manifest --prepare-only                     # Colab: re-create images from manifests

Manifest = manifests/{domain}.jsonl (tracked in git). Images = data/images/{domain}/{image_id}.png (not tracked).
Boxes in manifests are [x1, y1, x2, y2] in pixels of the resized image (the image the VLM sees).

Selection (D-05, D-05b, D-06b): images with 2-20 non-crowd target instances are put in a seeded order (per COCO class /
per RF100-VL split, seeds unchanged since Phase 1), THEN filtered: an image is dropped if any target box is smaller than
min_target_box_area at original resolution (COCO small-object definition) or if it contains a class listed in
exclude_images_with. Filtering after ordering keeps every surviving image in its Phase-1 position.
manifests/selection_report.json records pool sizes per split/class and every image that left or joined the manifests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from vlmtrust.config import MANIFEST_DIR, data_dir, load_experiment, stable_seed
from vlmtrust.data import coco as coco_io
from vlmtrust.data import rf100
from vlmtrust.geometry import scale_box, smart_resize, xywh_to_xyxy


def image_path(rec: dict) -> Path:
    return data_dir() / "images" / rec["domain"] / f"{rec['image_id']}.png"


def pixel_sha256(img: Image.Image) -> str:
    return hashlib.sha256(img.convert("RGB").tobytes()).hexdigest()


def resize_for_vlm(src: Path, width: int, height: int) -> Image.Image:
    img = Image.open(src).convert("RGB")
    # BICUBIC matches the Qwen2-VL image processor's resample setting.
    return img.resize((width, height), Image.BICUBIC)


def _round_robin(per_class: dict[str, list], classes: list[str], total: int) -> list[tuple[str, object]]:
    """Interleave seeded per-class lists; an item used by one class is skipped for the others."""
    used: set = set()
    idx = {c: 0 for c in classes}
    out: list[tuple[str, object]] = []
    while len(out) < total:
        progressed = False
        for c in classes:
            if len(out) >= total:
                break
            lst = per_class[c]
            while idx[c] < len(lst) and lst[idx[c]] in used:
                idx[c] += 1
            if idx[c] < len(lst):
                item = lst[idx[c]]
                used.add(item)
                out.append((c, item))
                idx[c] += 1
                progressed = True
        if not progressed:
            raise RuntimeError(f"ran out of images after {len(out)}")
    return out


def norm_label(name: str) -> str:
    """Dataset class name -> normalized class name ("15ml_cap" -> "15ml cap"). D-06."""
    return name.lower().replace("_", " ").strip()


def display_label(name: str, dcfg: dict) -> str:
    """Normalized dataset class -> label shown to the VLM and detectors (identity unless display_names maps it). D-06b."""
    return (dcfg.get("display_names") or {}).get(name, name)


def target_status(target_anns: list[dict], other_names: set[str], cfg: dict, dcfg: dict) -> str:
    """Why an image that already has 2-20 non-crowd targets is or is not kept (D-05b, D-06b).
    'ok' | 'small_target' (a target box w*h < min_target_box_area at original resolution) | 'excluded_class:<names>'."""
    min_area = cfg["min_target_box_area"]
    if any(a["bbox"][2] * a["bbox"][3] < min_area for a in target_anns):
        return "small_target"
    hit = sorted(set(dcfg.get("exclude_images_with") or []) & other_names)
    return "excluded_class:" + ",".join(hit) if hit else "ok"


def _question(plural: str) -> str:
    return f"How many {plural} are in this image?"


def _make_record(domain, source, split, orig_id, file_ref, ow, oh, target, plural, anns, cats, cfg, dcfg) -> dict:
    """target = normalized DATASET class; labels in the record are display labels (D-06b)."""
    icfg = cfg["image"]
    h, w = smart_resize(oh, ow, icfg["patch_factor"], icfg["min_pixels"], icfg["max_pixels"])
    sx, sy = w / ow, h / oh
    shown_target = display_label(target, dcfg)
    tboxes, others, areas = [], [], []
    for a in anns:
        if a.get("iscrowd", 0):
            continue
        b = scale_box(xywh_to_xyxy(a["bbox"]), sx, sy, w, h)
        name = norm_label(cats[a["category_id"]])
        if name == target:
            tboxes.append(b)
            areas.append(a["bbox"][2] * a["bbox"][3])
        else:
            shown = display_label(name, dcfg)
            if shown == shown_target:  # would make the count ambiguous; exclude_images_with must have removed it
                raise ValueError(f"{domain}/{orig_id}: class {name!r} is shown as the target label {shown!r}")
            others.append({"label": shown, "box": b})
    return {
        "image_id": f"{domain}-{split}-{orig_id}",
        "domain": domain,
        "source": source,
        "split": split,
        "orig_id": orig_id,
        "file": file_ref,
        "orig_w": ow,
        "orig_h": oh,
        "width": w,
        "height": h,
        "target_class": shown_target,
        "dataset_class": target,
        "question": _question(plural),
        "gt_count": len(tboxes),
        "min_target_area_orig": round(min(areas), 1) if areas else None,
        "target_boxes": tboxes,
        "other_objects": others,
    }


def select_coco(cfg) -> tuple[list[dict], dict]:
    """Returns (records, report). report["status"] maps (class, image_id) -> target_status for every ordered image."""
    d = cfg["domains"]["coco"]
    lo, hi = cfg["targets_per_image"]["min"], cfg["targets_per_image"]["max"]
    total = cfg["images_per_domain"]
    data = coco_io.load_val(data_dir() / "raw")
    cats = {c["id"]: c["name"] for c in data["categories"]}
    name2id = {v: k for k, v in cats.items()}
    imgs = {im["id"]: im for im in data["images"]}
    anns_by_img = defaultdict(list)
    for a in data["annotations"]:
        anns_by_img[a["image_id"]].append(a)

    per_class: dict[str, list[int]] = {}
    status: dict[tuple[str, str], str] = {}
    pools: dict[str, dict] = {}
    for cls in d["classes"]:
        cid = name2id[cls]
        q = []
        for iid, anns in anns_by_img.items():
            mine = [a for a in anns if a["category_id"] == cid]
            if any(a.get("iscrowd", 0) for a in mine):
                continue  # crowd regions cannot be counted
            if lo <= len(mine) <= hi:
                q.append(iid)
        q.sort()
        random.Random(stable_seed("coco", cls, "order")).shuffle(q)   # Phase-1 order (D-05)
        kept = []
        for iid in q:
            mine = [a for a in anns_by_img[iid] if a["category_id"] == cid]
            others = {norm_label(cats[a["category_id"]]) for a in anns_by_img[iid] if a["category_id"] != cid}
            s = target_status(mine, others, cfg, d)
            status[(cls, f"coco-val2017-{iid}")] = s
            if s == "ok":
                kept.append(iid)
        per_class[cls] = kept
        pools[cls] = {"base_2_20": len(q), "after_filters": len(kept)}
        print(f"coco/{cls}: {len(q)} images with 2-20 targets, {len(kept)} after the small-object rule")

    excl = {e["image_id"]: e["reason"] for e in cfg.get("image_exclusions") or []}
    for cls in d["classes"]:
        for iid in list(per_class[cls]):
            if f"coco-val2017-{iid}" in excl:
                log_exclusion("coco", f"coco-val2017-{iid}", excl[f"coco-val2017-{iid}"])
                per_class[cls].remove(iid)
    picked = _round_robin(per_class, d["classes"], min(total, len({i for v in per_class.values() for i in v})))
    recs = []
    rank_in_class: Counter = Counter()
    for rank, (cls, iid) in enumerate(picked):
        im = imgs[iid]
        r = _make_record("coco", "coco_val2017", "val2017", iid, im["file_name"], im["width"], im["height"],
                         cls, d["plurals"][cls], anns_by_img[iid], cats, cfg, d)
        r["url"] = coco_io.IMG_URL.format(file_name=im["file_name"])
        r["rank"] = rank
        r["class_rank"] = rank_in_class[cls]
        rank_in_class[cls] += 1
        recs.append(r)
    return recs, {"pools": pools, "selected_by_class": dict(Counter(r["target_class"] for r in recs)), "status": status}


def select_rf100(cfg, domain: str) -> tuple[list[dict], dict]:
    """Returns (records, report). Splits in config order (test, valid, then train as refill, D-05b)."""
    d = cfg["domains"][domain]
    name, target = d["dataset"], d["target_class"]
    if not name or not target:
        raise ValueError(f"{domain}: dataset/target_class not set in configs/experiment.yaml")
    lo, hi = cfg["targets_per_image"]["min"], cfg["targets_per_image"]["max"]
    total = cfg["images_per_domain"]
    ann_root = data_dir() / "raw" / "rf100vl_ann" / name
    rf100.stream_annotations(name, ann_root)
    ordered: list[tuple[str, dict, dict]] = []
    status: dict[tuple[str, str], str] = {}
    pools: dict[str, dict] = {}
    for split in d["splits"]:
        coco = rf100.load_split(ann_root / split / "_annotations.coco.json")
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        anns_by_img = defaultdict(list)
        for a in coco["annotations"]:
            anns_by_img[a["image_id"]].append(a)
        q = []
        for im in coco["images"]:
            mine = [a for a in anns_by_img[im["id"]] if norm_label(cats[a["category_id"]]) == target]
            if any(a.get("iscrowd", 0) for a in mine):
                continue
            if lo <= len(mine) <= hi:
                q.append(im["id"])
        q.sort()
        random.Random(stable_seed(domain, name, split, "order")).shuffle(q)   # Phase-1 order for test/valid (D-05)
        imgs = {im["id"]: im for im in coco["images"]}
        n_ok = Counter()
        for i in q:
            anns = anns_by_img[i]
            mine = [a for a in anns if norm_label(cats[a["category_id"]]) == target]
            others = {norm_label(cats[a["category_id"]]) for a in anns} - {target}
            s = target_status(mine, others, cfg, d)
            status[(target, f"{domain}-{split}-{i}")] = s
            n_ok[s.split(":")[0]] += 1
            if s == "ok":
                ordered.append((split, imgs[i], {"anns": anns, "cats": cats}))
        pools[split] = {"base_2_20": len(q), "after_filters": n_ok["ok"], "small_target": n_ok["small_target"],
                        "excluded_class": n_ok["excluded_class"]}
        print(f"{domain}/{name}/{split}: {len(q)} images with 2-20 targets, {n_ok['ok']} after filters "
              f"(small_target {n_ok['small_target']}, excluded_class {n_ok['excluded_class']})")
    # Exclusions (configs/experiment.yaml image_exclusions, each with a reason) are logged, never silent.
    excl = {e["image_id"]: e["reason"] for e in cfg.get("image_exclusions") or []}
    kept = []
    for split, im, extra in ordered:
        iid = f"{domain}-{split}-{im['id']}"
        if iid in excl:
            log_exclusion(domain, iid, excl[iid])
            continue
        kept.append((split, im, extra))
    if len(kept) < total:
        # Per user instruction (Dec 4): use what remains and report the count; do not swap datasets (D-04b).
        print(f"WARNING {domain}: only {len(kept)} usable images (< {total}); using all of them")
    recs = []
    plural = d["plural"]
    for rank, (split, im, extra) in enumerate(kept[:total]):
        member = f"{name}/{split}/{im['file_name']}"
        r = _make_record(domain, f"rf100vl/{name}", split, im["id"], member, im["width"], im["height"],
                         target, plural, extra["anns"], extra["cats"], cfg, d)
        r["tar"] = f"{name}.tar"
        r["rank"] = rank
        r["class_rank"] = rank
        recs.append(r)
    return recs, {"pools": pools, "selected_by_split": dict(Counter(r["split"] for r in recs)), "status": status}


def fetch_originals(recs: list[dict]) -> dict[str, Path]:
    """Download originals (COCO per image; RF100-VL tar once) and return image_id -> path."""
    raw = data_dir() / "raw"
    out: dict[str, Path] = {}
    by_tar = defaultdict(list)
    for r in recs:
        if r["source"].startswith("coco_"):  # coco_val2017 (study) or coco_train2017 (calibration only, D-29)
            out[r["image_id"]] = coco_io.download_image(r["file"], raw, r["split"])
        else:
            by_tar[r["tar"]].append(r)
    for tar_name, rs in by_tar.items():
        tar_path = rf100.download_tar(tar_name[:-4], raw / "hf_cache")
        got = rf100.extract_members(tar_path, [r["file"] for r in rs], raw / "rf100vl_img")
        for r in rs:
            out[r["image_id"]] = got[r["file"]]
    return out


def prepare_images(recs: list[dict], verify: bool) -> int:
    """Create resized PNGs. Returns number of pixel-hash mismatches (verify=True) or 0."""
    srcs = fetch_originals(recs)
    mismatches = 0
    for r in recs:
        dst = image_path(r)
        dst.parent.mkdir(parents=True, exist_ok=True)
        img = resize_for_vlm(srcs[r["image_id"]], r["width"], r["height"])
        if not dst.exists():
            img.save(dst, format="PNG")
        h = pixel_sha256(img)
        if verify:
            if r.get("pixel_sha256") and r["pixel_sha256"] != h:
                mismatches += 1
                print(f"WARNING pixel hash mismatch: {r['image_id']}")
        else:
            r["pixel_sha256"] = h
    return mismatches


def log_exclusion(domain: str, image_id: str, reason: str) -> None:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    p = MANIFEST_DIR / "exclusions.jsonl"
    seen = set()
    if p.exists():
        seen = {(json.loads(l)["image_id"]) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}
    if image_id not in seen:
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps({"domain": domain, "image_id": image_id, "reason": reason}) + "\n")
    print(f"excluded {image_id}: {reason}")


def write_vocab(domain: str, cfg: dict) -> Path:
    """Dataset-level class vocabulary (all classes with >= 1 annotation), as display labels (D-06b, D-23)."""
    if domain == "coco":
        data = coco_io.load_val(data_dir() / "raw")
        vocab = sorted({norm_label(c["name"]) for c in data["categories"]})
    else:
        dcfg = cfg["domains"][domain]
        root = data_dir() / "raw" / "rf100vl_ann" / dcfg["dataset"]
        vocab_set = set()
        for ann in root.rglob("_annotations.coco.json"):
            coco = rf100.load_split(ann)
            used = {a["category_id"] for a in coco["annotations"]}
            vocab_set.update(display_label(norm_label(c["name"]), dcfg) for c in coco["categories"] if c["id"] in used)
        vocab = sorted(vocab_set)
    p = MANIFEST_DIR / f"vocab_{domain}.json"
    p.write_text(json.dumps(vocab, indent=1), encoding="utf-8")
    return p


def write_manifest(domain: str, recs: list[dict]) -> Path:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    p = MANIFEST_DIR / f"{domain}.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    return p


def load_manifest(domain: str) -> list[dict]:
    p = MANIFEST_DIR / f"{domain}.jsonl"
    with open(p, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def diff_vs_previous(domain: str, previous: list[dict], recs: list[dict], status: dict) -> dict:
    """Which Phase-1 manifest images left (with the rule that removed them) and which joined."""
    new_ids = {r["image_id"] for r in recs}
    old_ids = {r["image_id"] for r in previous}
    removed = []
    for r in previous:
        if r["image_id"] in new_ids:
            continue
        s = status.get((r.get("dataset_class", r["target_class"]), r["image_id"]), "not_in_pool")
        removed.append({"image_id": r["image_id"], "reason": "displaced" if s == "ok" else s})
    added = [{"image_id": r["image_id"], "split": r["split"]} for r in recs if r["image_id"] not in old_ids]
    return {"previous_n": len(previous), "kept": len(old_ids & new_ids), "removed_n": len(removed),
            "removed_by_reason": dict(Counter(x["reason"].split(":")[0] for x in removed)),
            "added_n": len(added), "removed": removed, "added": added}


def write_selection_report(domain: str, report: dict) -> Path:
    p = MANIFEST_DIR / "selection_report.json"
    allrep = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    allrep[domain] = report
    p.write_text(json.dumps(allrep, indent=1), encoding="utf-8")
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="*", default=["coco", "aerial", "industrial"])
    ap.add_argument("--prepare-only", action="store_true", help="re-create images from existing manifests (Colab)")
    args = ap.parse_args()
    cfg = load_experiment()
    for domain in args.domains:
        if args.prepare_only:
            recs = load_manifest(domain)
            bad = prepare_images(recs, verify=True)
            print(f"{domain}: prepared {len(recs)} images, {bad} hash mismatches")
            continue
        previous = load_manifest(domain) if (MANIFEST_DIR / f"{domain}.jsonl").exists() else []
        recs, rep = select_coco(cfg) if domain == "coco" else select_rf100(cfg, domain)
        prepare_images(recs, verify=False)
        p = write_manifest(domain, recs)
        write_vocab(domain, cfg)
        status = rep.pop("status")
        rep["selected_n"] = len(recs)
        rep["rule"] = {"targets_per_image": cfg["targets_per_image"], "min_target_box_area": cfg["min_target_box_area"],
                       "exclude_images_with": cfg["domains"][domain].get("exclude_images_with") or []}
        rep["vs_previous_manifest"] = diff_vs_previous(domain, previous, recs, status)
        write_selection_report(domain, rep)
        v = rep["vs_previous_manifest"]
        counts = Counter(r["target_class"] for r in recs)
        print(f"{domain}: wrote {len(recs)} records to {p.name}; classes={dict(counts)}; "
              f"vs previous manifest: kept {v['kept']}, removed {v['removed_n']} {v['removed_by_reason']}, added {v['added_n']}")


if __name__ == "__main__":
    main()
