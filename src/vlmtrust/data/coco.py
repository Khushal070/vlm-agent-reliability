"""COCO val2017: annotations (one-time zip) and per-image downloads (no full image zip needed)."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import requests

ANN_ZIP_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMG_URL = "http://images.cocodataset.org/val2017/{file_name}"


def _download(url: str, dest: Path, timeout: int = 60) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    tmp.replace(dest)
    return dest


def ensure_val_annotations(raw_dir: Path) -> Path:
    """Return path to instances_val2017.json, downloading/extracting once."""
    out = raw_dir / "coco" / "instances_val2017.json"
    if out.exists():
        return out
    zpath = _download(ANN_ZIP_URL, raw_dir / "coco" / "annotations_trainval2017.zip")
    with zipfile.ZipFile(zpath) as z:
        out.write_bytes(z.read("annotations/instances_val2017.json"))
    return out


def load_val(raw_dir: Path) -> dict:
    with open(ensure_val_annotations(raw_dir), "r", encoding="utf-8") as f:
        return json.load(f)


def download_image(file_name: str, raw_dir: Path) -> Path:
    return _download(IMG_URL.format(file_name=file_name), raw_dir / "coco" / "val2017" / file_name)
