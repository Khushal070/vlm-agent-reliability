"""Render GT boxes for visual checks (dataset selection, manifest spot checks).

    python -m vlmtrust.data.render --rf100 smd-components --cls capacitor --n 12
    python -m vlmtrust.data.render --manifest coco --n 12
"""
from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from vlmtrust.config import data_dir, load_experiment, results_dir, stable_seed
from vlmtrust.data import rf100
from vlmtrust.geometry import xywh_to_xyxy

TILE = 420


def draw(img: Image.Image, target_boxes, other_boxes, title: str) -> Image.Image:
    img = img.convert("RGB").copy()
    d = ImageDraw.Draw(img)
    lw = max(2, round(max(img.size) / 250))
    for b in other_boxes:
        d.rectangle(b, outline=(160, 160, 160), width=max(1, lw // 2))
    for b in target_boxes:
        d.rectangle(b, outline=(255, 0, 80), width=lw)
    img.thumbnail((TILE, TILE))
    canvas = Image.new("RGB", (TILE, TILE + 22), "white")
    canvas.paste(img, (0, 22))
    ImageDraw.Draw(canvas).text((4, 4), title, fill=(0, 0, 0))
    return canvas


def grid(tiles: list[Image.Image], cols: int = 4) -> Image.Image:
    rows = (len(tiles) + cols - 1) // cols
    g = Image.new("RGB", (cols * TILE, rows * (TILE + 22)), "white")
    for i, t in enumerate(tiles):
        g.paste(t, ((i % cols) * TILE, (i // cols) * (TILE + 22)))
    return g


def render_rf100(name: str, cls: str, n: int) -> Path:
    cfg = load_experiment()
    lo, hi = cfg["targets_per_image"]["min"], cfg["targets_per_image"]["max"]
    ann_root = data_dir() / "raw" / "rf100vl_ann" / name
    rf100.stream_annotations(name, ann_root)
    picks = []
    for split in ("test", "valid"):
        coco = rf100.load_split(ann_root / split / "_annotations.coco.json")
        cats = {c["id"]: c["name"].lower() for c in coco["categories"]}
        by_img = defaultdict(list)
        for a in coco["annotations"]:
            by_img[a["image_id"]].append(a)
        q = [im for im in coco["images"]
             if lo <= sum(cats[a["category_id"]] == cls for a in by_img[im["id"]]) <= hi]
        random.Random(stable_seed("render", name, split)).shuffle(q)
        picks += [(split, im, by_img[im["id"]], cats) for im in q]
    picks = picks[:n]
    tar = rf100.download_tar(name, data_dir() / "raw" / "hf_cache")
    members = [f"{name}/{s}/{im['file_name']}" for s, im, _, _ in picks]
    files = rf100.extract_members(tar, members, data_dir() / "raw" / "rf100vl_img")
    tiles = []
    for (s, im, anns, cats), m in zip(picks, members):
        tb = [xywh_to_xyxy(a["bbox"]) for a in anns if cats[a["category_id"]] == cls]
        ob = [xywh_to_xyxy(a["bbox"]) for a in anns if cats[a["category_id"]] != cls]
        tiles.append(draw(Image.open(files[m]), tb, ob, f"{s}/{im['id']} {cls}={len(tb)} other={len(ob)}"))
    out = results_dir() / "profiling" / f"render_{name}_{cls.replace(' ', '_')}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    grid(tiles).save(out)
    return out


def render_manifest(domain: str, n: int) -> Path:
    from vlmtrust.data.build_manifest import image_path, load_manifest

    recs = load_manifest(domain)[:n]
    tiles = [draw(Image.open(image_path(r)), r["target_boxes"], [o["box"] for o in r["other_objects"]],
                  f"{r['image_id']} {r['target_class']}={r['gt_count']}") for r in recs]
    out = results_dir() / "profiling" / f"render_manifest_{domain}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    grid(tiles).save(out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rf100")
    ap.add_argument("--cls")
    ap.add_argument("--manifest")
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    print(render_rf100(a.rf100, a.cls.lower(), a.n) if a.rf100 else render_manifest(a.manifest, a.n))
