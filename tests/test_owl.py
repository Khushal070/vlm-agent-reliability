"""OWLv2 as served (D-29): class-wise NMS, NMS/threshold order, frozen thresholds, and "contradicted" = served list."""
import json
import random

import pytest
from PIL import Image

from vlmtrust.config import load_experiment
from vlmtrust.detectors.owl import (after_nms, duplicate_rate, nms_classwise, owl_serve_params, serve_owlv2,
                                    target_count, to_served)
from vlmtrust.tools.toolbox import ToolBox

CFG = load_experiment()


def test_nms_suppresses_same_label_overlap_only():
    boxes = [[0, 0, 10, 10], [1, 0, 11, 10], [0, 0, 10, 10], [50, 50, 60, 60]]
    scores = [0.9, 0.8, 0.7, 0.6]
    labels = ["boat", "boat", "car", "boat"]
    # box 1 overlaps box 0 (IoU 9/11 > 0.5, same label) -> suppressed; box 2 same place but other label -> kept
    assert nms_classwise(boxes, scores, labels, 0.5) == [0, 2, 3]


def test_nms_iou_exactly_at_threshold_is_suppressed():
    # b lies inside a and has half its area: IoU = 50 / 100 = 0.5 exactly
    a, b = [0, 0, 10, 10], [0, 0, 10, 5]
    assert nms_classwise([a, b], [0.9, 0.8], ["x", "x"], 0.5) == [0]
    assert nms_classwise([a, b], [0.9, 0.8], ["x", "x"], 0.51) == [0, 1]


def test_nms_ties_keep_lower_index():
    assert nms_classwise([[0, 0, 10, 10], [0, 0, 10, 10]], [0.5, 0.5], ["x", "x"], 0.5) == [0]


def _random_cache(seed, n=60):
    rng = random.Random(seed)
    boxes, scores, labels = [], [], []
    for _ in range(n):
        x, y = rng.randrange(0, 200), rng.randrange(0, 200)
        w, h = rng.randrange(5, 60), rng.randrange(5, 60)
        boxes.append([x, y, x + w, y + h])
        scores.append(round(rng.uniform(0.01, 0.9), 4))
        labels.append(rng.choice(["boat", "car"]))
    for i in range(0, n, 4):  # near-copies, as OWLv2 emits from neighbouring patches
        boxes.append([v + 1 for v in boxes[i]])
        scores.append(round(scores[i] * 0.9, 4))
        labels.append(labels[i])
    return {"boxes": boxes, "scores": scores, "labels": labels}


@pytest.mark.parametrize("seed", range(5))
def test_nms_then_threshold_equals_threshold_then_nms(seed):
    """owl.py docstring: the sweep reuses one NMS pass, which is valid only if the two orders give the same boxes."""
    rec = _random_cache(seed)
    kept_all = after_nms(rec, 0.5)
    for t in (0.05, 0.1, 0.2, 0.35, 0.5, 0.8):
        keep = [i for i, s in enumerate(rec["scores"]) if s >= t]
        sub = {k: [rec[k][i] for i in keep] for k in rec}
        assert to_served(kept_all, t) == to_served(after_nms(sub, 0.5), t)


@pytest.mark.parametrize("seed", range(5))
def test_no_duplicates_after_nms(seed):
    rec = _random_cache(seed)
    served = serve_owlv2(rec, 0.01, 0.5)
    for lab in ("boat", "car"):
        d = [x for x in served if x["label"] == lab]
        assert duplicate_rate([x["box"] for x in d], [x["score"] for x in d], 0.5) in (0.0, None)
    raw = [i for i, l in enumerate(rec["labels"]) if l == "boat"]
    assert duplicate_rate([rec["boxes"][i] for i in raw], [rec["scores"][i] for i in raw], 0.5) > 0  # input had dups


def test_served_format_and_order():
    rec = {"boxes": [[0.4, 0.6, 10.4, 10.6], [50, 50, 60, 60]], "scores": [0.123, 0.456], "labels": ["boat", "boat"]}
    s = serve_owlv2(rec, 0.1, 0.5)
    assert s == [{"label": "boat", "box": [50, 50, 60, 60], "score": 0.46},
                 {"label": "boat", "box": [0, 1, 10, 11], "score": 0.12}]
    assert serve_owlv2(rec, 0.2, 0.5) == s[:1] and target_count(s, "boat") == 2


def test_serve_params_refuse_uncalibrated_domain():
    cfg = json.loads(json.dumps(CFG))
    cfg["detectors"]["owlv2"]["thresholds"] = {"coco": None, "aerial": 0.2, "industrial": 0.3}
    with pytest.raises(SystemExit):
        owl_serve_params(cfg, "coco")
    assert owl_serve_params(cfg, "aerial") == (0.2, CFG["detectors"]["owlv2"]["nms_iou"])


def test_second_detector_event_counts_the_served_list():
    """D-11 / D-29: the contradiction test reads owl_target_count, which must be the count of target-label boxes in
    exactly the list the agent was shown."""
    rec = _random_cache(3)
    served = serve_owlv2(rec, 0.3, 0.5)
    tb = ToolBox(["second_detector"], Image.new("RGB", (300, 300)), {"meta": {"tool_count": 1}, "detections": []},
                 served, "boat", 28, 3136, 1003520, owl_serve={"threshold": 0.3, "nms_iou": 0.5})
    obs = tb.execute("second_detector", {})
    shown = json.loads(obs.text)
    assert shown == served
    assert obs.event["owl_target_count"] == sum(1 for d in shown if d["label"] == "boat")
    assert obs.event["owl_serve"] == {"threshold": 0.3, "nms_iou": 0.5}
