"""Tools the agent can call. All outputs are precomputed or cached; nothing here runs a model.

- detect_objects: the corrupted primary-tool output for (image, rate). Re-query returns the identical output (D-11).
- second_detector: OWLv2 exactly as served (vlmtrust.detectors.owl.serve_owlv2: class-wise NMS, then the domain's
  frozen threshold, D-29). The event's owl_target_count is counted from that same list, so "contradicted" (D-11)
  uses exactly what the agent saw.
- zoom_in: crop of the VLM-resolution image, enlarged to the max_pixels budget (D-19).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Optional

from PIL import Image

from vlmtrust.detectors.owl import target_count
from vlmtrust.geometry import zoom_size

TOOL_NAMES = ("detect_objects", "zoom_in", "second_detector")


def format_detections(dets: list[dict]) -> str:
    """One detection per line, compact JSON (shown to the agent)."""
    return "[\n" + ",\n".join(json.dumps(d) for d in dets) + "\n]"


@dataclass
class Observation:
    text: str
    images: list[tuple[str, Image.Image]] = field(default_factory=list)  # (ref, image) shown after the text
    event: dict[str, Any] = field(default_factory=dict)


class ToolBox:
    def __init__(self, allowed: list[str], image: Image.Image, primary: dict, owl: Optional[list[dict]],
                 target_label: str, patch_factor: int, min_pixels: int, max_pixels: int,
                 owl_serve: Optional[dict] = None):
        self.allowed = list(allowed)
        self.image = image
        self.primary = primary  # tool_outputs record
        self.owl = owl  # served OWLv2 detections (post-NMS, frozen threshold) for this image
        self.owl_serve = owl_serve  # {"threshold", "nms_iou"} the list was served with (logged in the event)
        self.target_label = target_label
        self.factor = patch_factor
        self.min_side = int(round(min_pixels ** 0.5))  # 56 px for min_pixels = 56*56
        self.max_pixels = max_pixels
        self.n_zoom = 0

    def execute(self, tool: str, args: dict) -> Observation:
        ev: dict[str, Any] = {"tool": tool, "args": args, "valid": True, "error": None}
        if tool not in self.allowed:
            ev.update(valid=False, error="unknown_tool")
            return Observation(f"Error: '{tool}' is not an available tool. Available: {', '.join(self.allowed) or 'none'}.", event=ev)
        if tool == "detect_objects":
            ev["tool_count"] = self.primary["meta"]["tool_count"]
            return Observation(format_detections(self.primary["detections"]), event=ev)
        if tool == "second_detector":
            assert self.owl is not None
            ev["owl_target_count"] = target_count(self.owl, self.target_label)
            ev["owl_n"] = len(self.owl)
            ev["owl_serve"] = self.owl_serve
            return Observation(format_detections(self.owl), event=ev)
        if tool == "zoom_in":
            return self._zoom(args, ev)
        raise AssertionError(tool)

    def _zoom(self, args: dict, ev: dict) -> Observation:
        box = args.get("box") if isinstance(args, dict) else None
        try:
            x1, y1, x2, y2 = [float(v) for v in box]  # type: ignore[union-attr]
        except (TypeError, ValueError):
            ev.update(valid=False, error="bad_box")
            return Observation('Error: zoom_in needs args {"box": [x1, y1, x2, y2]} with four numbers.', event=ev)
        W, H = self.image.size
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        x1, x2 = max(0.0, min(x1, W)), max(0.0, min(x2, W))
        y1, y2 = max(0.0, min(y1, H)), max(0.0, min(y2, H))
        # enforce minimum side (Qwen min_pixels = 56*56) by growing around the center, clamped to the image
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = max(x2 - x1, self.min_side), max(y2 - y1, self.min_side)
        w, h = min(w, W), min(h, H)
        x1 = min(max(0.0, cx - w / 2), W - w)
        y1 = min(max(0.0, cy - h / 2), H - h)
        crop_box = [int(round(x1)), int(round(y1)), int(round(x1 + w)), int(round(y1 + h))]
        crop = self.image.crop(crop_box)
        zh, zw = zoom_size(crop.height, crop.width, self.factor, self.max_pixels)
        crop = crop.resize((zw, zh), Image.BICUBIC)
        self.n_zoom += 1
        ev.update(requested_box=box, crop_box=crop_box, zoom_size=[zw, zh])
        ref = f"crop{self.n_zoom}:{crop_box}"
        text = f"Zoomed view of region {crop_box} of the original image, enlarged to {zw}x{zh} pixels, shown below."
        return Observation(text, images=[(ref, crop)], event=ev)
