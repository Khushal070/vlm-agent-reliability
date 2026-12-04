"""Select images, generate counting questions, pre-resize to the Qwen grid, write manifests.

    python -m vlmtrust.data.build_manifest --domains coco aerial industrial   # laptop: select + write manifests
    python -m vlmtrust.data.build_manifest --prepare-only                     # Colab: re-create images from manifests

Manifest = manifests/{domain}.jsonl (tracked in git). Images = data/images/{domain}/{image_id}.png (not tracked).
Boxes in manifests are [x1, y1, x2, y2] in pixels of the resized image (the image the VLM sees).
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
    """Dataset class name -> label shown to the agent ("15ml_cap" -> "15ml cap"). D-06."""
    return name.lower().replace("_", " ").strip()


def _question(plural: str) -> str:
    return f"How many {plural} are in this image?"


def _make_record(domain, source, split, orig_id, file_ref, ow, oh, target, plural, anns, cats, cfg) -> dict:
    icfg = cfg["image"]
    h, w = smart_resize(oh, ow, icfg["patch_factor"], icfg["min_pixels"], icfg["max_pixels"])
    sx, sy = w / ow, h / oh
    tboxes, others = [], []
    for a in anns:
        if a.get("iscrowd", 0):
            continue
        b = scale_box(xywh_to_xyxy(a["bbox"]), sx, sy, w, h)
        name = norm_label(cats[a["category_id"]])
        if name == target:
            tboxes.append(b)
        else:
            others.append({"label": name, "box": b})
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
        "target_class": target,
        "question": _question(plural),
        "gt_count": len(tboxes),
        "target_boxes": tboxes,
        "other_objects": others,
    }


def select_coco(cfg) -> list[dict]:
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
        random.Random(stable_seed("coco", cls, "order")).shuffle(q)
        per_class[cls] = q
        print(f"coco/{cls}: {len(q)} qualifying images")

    excl = {e["image_id"]: e["reason"] for e in cfg.get("image_exclusions") or []}
    for cls in d["classes"]:
        for iid in list(per_class[cls]):
            if f"coco-val2017-{iid}" in excl:
                log_exclusion("coco", f"coco-val2017-{iid}", excl[f"coco-val2017-{iid}"])
                per_class[cls].remove(iid)
    picked = _round_robin(per_class, d["classes"], total)
    recs = []
    rank_in_class: Counter = Counter()
    for rank, (cls, iid) in enumerate(picked):
        im = imgs[iid]
        r = _make_record("coco", "coco_val2017", "val2017", iid, im["file_name"], im["width"], im["height"],
                         cls, d["plurals"][cls], anns_by_img[iid], cats, cfg)
        r["url"] = coco_io.IMG_URL.format(file_name=im["file_name"])
        r["rank"] = rank
        r["class_rank"] = rank_in_class[cls]
        rank_in_class[cls] += 1
        recs.append(r)
    return recs


def select_rf100(cfg, domain: str) -> list[dict]:
    d = cfg["domains"][domain]
    name, target = d["dataset"], d["target_class"]
    if not name or not target:
        raise ValueError(f"{domain}: dataset/target_class not set in configs/experiment.yaml")
    lo, hi = cfg["targets_per_image"]["min"], cfg["targets_per_image"]["max"]
    total = cfg["images_per_domain"]
    ann_root = data_dir() / "raw" / "rf100vl_ann" / name
    rf100.stream_annotations(name, ann_root)
    ordered: list[tuple[str, dict, dict]] = []
    split_data = {}
    for split in d["splits"]:
        coco = rf100.load_split(ann_root / split / "_annotations.coco.json")
        split_data[split] = coco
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
        random.Random(stable_seed(domain, name, split, "order")).shuffle(q)
        print(f"{domain}/{name}/{split}: {len(q)} qualifying images")
        imgs = {im["id"]: im for im in coco["images"]}
        ordered += [(split, imgs[i], {"anns": anns_by_img[i], "cats": cats}) for i in q]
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
        # Per user instruction (Dec 4): use what remains and report the count; do not swap datasets.
        print(f"WARNING {domain}: only {len(kept)} usable images (< {total}); using all of them")
    recs = []
    plural = d["plural"]
    for rank, (split, im, extra) in enumerate(kept[:total]):
        member = f"{name}/{split}/{im['file_name']}"
        r = _make_record(domain, f"rf100vl/{name}", split, im["id"], member, im["width"], im["height"],
                         target, plural, extra["anns"], extra["cats"], cfg)
        r["tar"] = f"{name}.tar"
        r["rank"] = rank
        r["class_rank"] = rank
        recs.append(r)
    return recs


def fetch_originals(recs: list[dict]) -> dict[str, Path]:
    """Download originals (COCO per image; RF100-VL tar once) and return image_id -> path."""
    raw = data_dir() / "raw"
    out: dict[str, Path] = {}
    by_tar = defaultdict(list)
    for r in recs:
        if r["source"] == "coco_val2017":
            out[r["image_id"]] = coco_io.download_image(r["file"], raw)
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


def swap_labels(recs: list[dict], override: str | None = None) -> dict[str, str | None]:
    """Most frequent non-target class co-occurring with each target class (image counts; ties alphabetical). D-09."""
    out = {}
    if override:
        return {t: override for t in sorted({r["target_class"] for r in recs})}
    for target in sorted({r["target_class"] for r in recs}):
        c: Counter = Counter()
        for r in recs:
            if r["target_class"] == target:
                for lab in {o["label"] for o in r["other_objects"]}:
                    c[lab] += 1
        out[target] = min(c.items(), key=lambda kv: (-kv[1], kv[0]))[0] if c else None
    return out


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
    """Dataset-level class vocabulary (all classes with >= 1 annotation), normalized labels."""
    if domain == "coco":
        data = coco_io.load_val(data_dir() / "raw")
        vocab = sorted({norm_label(c["name"]) for c in data["categories"]})
    else:
        name = cfg["domains"][domain]["dataset"]
        root = data_dir() / "raw" / "rf100vl_ann" / name
        vocab_set = set()
        for ann in root.rglob("_annotations.coco.json"):
            coco = rf100.load_split(ann)
            used = {a["category_id"] for a in coco["annotations"]}
            vocab_set.update(norm_label(c["name"]) for c in coco["categories"] if c["id"] in used)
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
        recs = select_coco(cfg) if domain == "coco" else select_rf100(cfg, domain)
        prepare_images(recs, verify=False)
        p = write_manifest(domain, recs)
        write_vocab(domain, cfg)
        counts = Counter(r["target_class"] for r in recs)
        sl = swap_labels(recs, cfg["domains"][domain].get("swap_label_override"))
        print(f"{domain}: wrote {len(recs)} records to {p.name}; classes={dict(counts)}; swap labels={sl}")


if __name__ == "__main__":
    main()
