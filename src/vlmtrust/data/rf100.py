"""RF100-VL access through the Hugging Face mirror LibreYOLO/rf100-vl (one .tar per dataset).

Tar layout: <dataset>/{train,valid,test}/_annotations.coco.json + images, plus README files.
"""
from __future__ import annotations

import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import requests

HF_REPO = "LibreYOLO/rf100-vl"


def tar_url(name: str) -> str:
    return f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/{name}.tar"


def stream_annotations(name: str, out_dir: Path, timeout: int = 60) -> list[Path]:
    """Stream a dataset tar and keep only annotation JSONs and READMEs (images are skipped)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    done_flag = out_dir / ".complete"
    if done_flag.exists():
        return sorted(out_dir.rglob("_annotations.coco.json"))
    kept: list[Path] = []
    with requests.get(tar_url(name), stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        resp.raw.decode_content = True
        with tarfile.open(fileobj=resp.raw, mode="r|*") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                base = member.name.rsplit("/", 1)[-1]
                if base == "_annotations.coco.json" or base.startswith("README"):
                    parts = member.name.split("/")
                    rel = Path(*parts[1:]) if len(parts) > 1 else Path(base)
                    dest = out_dir / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    f = tar.extractfile(member)
                    assert f is not None
                    dest.write_bytes(f.read())
                    kept.append(dest)
    done_flag.write_text("ok")
    return sorted(p for p in kept if p.name == "_annotations.coco.json")


def download_tar(name: str, cache_dir: Path) -> Path:
    """Full tar download (needed for the images of the chosen datasets)."""
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(repo_id=HF_REPO, filename=f"{name}.tar", repo_type="dataset", cache_dir=str(cache_dir))
    )


def extract_members(tar_path: Path, members: list[str], out_dir: Path) -> dict[str, Path]:
    """Extract only the listed members (paths inside the tar) to out_dir, preserving relative paths."""
    wanted = set(members)
    out: dict[str, Path] = {}
    with tarfile.open(tar_path, "r") as tar:
        for m in tar.getmembers():
            if m.name in wanted:
                dest = out_dir / m.name
                if not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    f = tar.extractfile(m)
                    assert f is not None
                    dest.write_bytes(f.read())
                out[m.name] = dest
    missing = wanted - set(out)
    if missing:
        raise FileNotFoundError(f"{len(missing)} members not found in {tar_path.name}, e.g. {sorted(missing)[:3]}")
    return out


def load_split(ann_path: Path) -> dict:
    with open(ann_path, "r", encoding="utf-8") as f:
        return json.load(f)


def profile_split(coco: dict, lo: int, hi: int) -> dict:
    """Per-category stats: images with lo..hi instances, total images, annotations."""
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    per_img: dict[int, Counter] = defaultdict(Counter)
    for a in coco["annotations"]:
        per_img[a["image_id"]][a["category_id"]] += 1
    stats = {}
    for cid, cname in cats.items():
        counts = [c[cid] for c in per_img.values() if c[cid] > 0]
        qual = [n for n in counts if lo <= n <= hi]
        if not counts:
            continue
        stats[cname] = {
            "images_with_class": len(counts),
            "images_qualifying": len(qual),
            "median_count_qualifying": sorted(qual)[len(qual) // 2] if qual else None,
            "max_count": max(counts),
            "annotations": sum(counts),
        }
    return {
        "n_images": len(coco["images"]),
        "n_annotations": len(coco["annotations"]),
        "categories": [c["name"] for c in coco["categories"]],
        "per_class": stats,
    }
