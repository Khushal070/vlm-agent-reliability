"""Boxes, IoU, and the Qwen2.5-VL resize rule.

Boxes are [x1, y1, x2, y2] in pixels of the resized image the VLM sees.
"""
from __future__ import annotations

import math
from typing import Sequence

Box = Sequence[float]


def iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def center_in(box: Box, region: Box) -> bool:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return region[0] <= cx <= region[2] and region[1] <= cy <= region[3]


def xywh_to_xyxy(b: Sequence[float]) -> list[float]:
    return [b[0], b[1], b[0] + b[2], b[1] + b[3]]


def scale_box(b: Box, sx: float, sy: float, w: int, h: int) -> list[int]:
    """Scale to the resized image and round to integer pixels, clipped to the image."""
    x1 = min(max(round(b[0] * sx), 0), w)
    y1 = min(max(round(b[1] * sy), 0), h)
    x2 = min(max(round(b[2] * sx), 0), w)
    y2 = min(max(round(b[3] * sy), 0), h)
    return [x1, y1, x2, y2]


# --- Qwen2.5-VL resize rule, copied from qwen_vl_utils.vision_process (Apache-2.0) ---
def _round_by(n: float, f: int) -> int:
    return round(n / f) * f


def _ceil_by(n: float, f: int) -> int:
    return math.ceil(n / f) * f


def _floor_by(n: float, f: int) -> int:
    return math.floor(n / f) * f


def smart_resize(height: int, width: int, factor: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    """Return (h, w): multiples of `factor`, area within [min_pixels, max_pixels], aspect kept."""
    h_bar = max(factor, _round_by(height, factor))
    w_bar = max(factor, _round_by(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, _floor_by(height / beta, factor))
        w_bar = max(factor, _floor_by(width / beta, factor))
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = _ceil_by(height * beta, factor)
        w_bar = _ceil_by(width * beta, factor)
    return h_bar, w_bar


def zoom_size(crop_h: int, crop_w: int, factor: int, max_pixels: int) -> tuple[int, int]:
    """Upscale a crop to the max_pixels budget (aspect kept, multiples of factor). D-19."""
    beta = math.sqrt(max_pixels / (crop_h * crop_w))
    return max(factor, _floor_by(crop_h * beta, factor)), max(factor, _floor_by(crop_w * beta, factor))
