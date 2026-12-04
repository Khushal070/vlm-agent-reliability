import itertools

import pytest

from vlmtrust.geometry import iou
from vlmtrust.tools.corruption import (
    DomainPools,
    ImageGT,
    assign_type_band,
    corrupt,
    n_corrupt,
)

IOU = 0.5


def make_gt(n=10, w=640, h=480):
    boxes = [[10 + 60 * (i % 10), 20 + 200 * (i // 10), 50 + 60 * (i % 10), 70 + 200 * (i // 10)] for i in range(n)]
    return ImageGT("img-1", w, h, "boat", boxes, [{"label": "car", "box": [500, 400, 560, 450]}])


def make_pools(swap_label="car"):
    return DomainPools(
        tp_scores=[0.6, 0.7, 0.8, 0.9],
        fp_scores=[0.36, 0.4, 0.45],
        target_sizes=[(40, 50), (30, 30), (60, 40)],
        swap_label=swap_label,
    )


SEEDS = {"objects": 1, "scores": 2, "corrupt": 3, "spurious": 4}


def run(rate, etype, band, gt=None, cands=None, seeds=SEEDS):
    gt = gt or make_gt()
    return corrupt(gt, rate, etype, band, make_pools(), cands or [], IOU, seeds)


@pytest.mark.parametrize(
    "rate,n,k",
    [(0.0, 10, 0), (0.1, 10, 1), (0.1, 2, 1), (0.1, 4, 1), (0.1, 15, 2), (0.3, 10, 3), (0.3, 5, 2),
     (0.5, 2, 1), (0.5, 5, 3), (0.5, 20, 10), (0.3, 20, 6)],
)
def test_n_corrupt(rate, n, k):
    assert n_corrupt(rate, n) == k


def test_zero_rate_is_exact_gt():
    out = run(0.0, None, None)
    assert out["meta"]["tool_count"] == out["meta"]["gt_count"] == 10
    assert out["meta"]["discrepancy"] == 0
    assert all(p["kind"] in ("correct", "other") for p in out["provenance"])


@pytest.mark.parametrize("rate", [0.1, 0.3, 0.5])
@pytest.mark.parametrize("etype,band", [("missed", None), ("swap", "high"), ("swap", "low"), ("spurious", "high"), ("spurious", "low")])
def test_exact_k_and_discrepancy(rate, etype, band):
    out = run(rate, etype, band)
    m = out["meta"]
    assert m["k"] == n_corrupt(rate, 10)
    assert m["discrepancy"] == m["k"]  # each corruption moves the count by exactly 1
    expected = 10 - m["k"] if etype in ("missed", "swap") else 10 + m["k"]
    assert m["tool_count"] == expected


def test_deterministic_and_identical_across_calls():
    a = run(0.3, "spurious", "low")
    b = run(0.3, "spurious", "low")
    assert a == b


def test_nested_across_rates():
    """The objects corrupted at 30% are a subset of those at 50% (same type)."""
    m30 = set(run(0.3, "missed", None)["meta"]["missed_gt_indices"])
    m50 = set(run(0.5, "missed", None)["meta"]["missed_gt_indices"])
    assert m30 < m50


def test_correct_box_scores_fixed_across_rates():
    a = run(0.1, "missed", None)
    b = run(0.5, "missed", None)
    sa = {p["gt_index"]: d["score"] for d, p in zip(a["detections"], a["provenance"]) if p["kind"] == "correct"}
    sb = {p["gt_index"]: d["score"] for d, p in zip(b["detections"], b["provenance"]) if p["kind"] == "correct"}
    for i in set(sa) & set(sb):
        assert sa[i] == sb[i]


def test_band_pools():
    hi = run(0.5, "swap", "high")
    lo = run(0.5, "swap", "low")
    hs = [d["score"] for d, p in zip(hi["detections"], hi["provenance"]) if p["kind"] == "swapped"]
    ls = [d["score"] for d, p in zip(lo["detections"], lo["provenance"]) if p["kind"] == "swapped"]
    assert set(hs) <= {0.6, 0.7, 0.8, 0.9}
    assert set(ls) <= {0.36, 0.4, 0.45}


def test_swap_labels():
    out = run(0.5, "swap", "high")
    sw = [d for d, p in zip(out["detections"], out["provenance"]) if p["kind"] == "swapped"]
    assert len(sw) == 5 and all(d["label"] == "car" for d in sw)


def test_spurious_iou_rule_gdino_then_random():
    gt = make_gt()
    cands = [
        {"box": [10, 20, 50, 70], "score": 0.99},   # duplicate of GT 0 -> rejected
        {"box": [100, 300, 140, 350], "score": 0.9},  # free, size ok -> accepted
        {"box": [102, 302, 142, 352], "score": 0.8},  # overlaps accepted one -> rejected
        {"box": [0, 0, 640, 480], "score": 0.95},     # too big for domain sizes -> rejected
    ]
    out = run(0.5, "spurious", "high", gt=gt, cands=cands)
    sp = [d["box"] for d, p in zip(out["detections"], out["provenance"]) if p["kind"] == "spurious"]
    assert len(sp) == 5
    assert [100, 300, 140, 350] in sp
    assert out["meta"]["spurious_sources"].count("gdino") == 1
    for s in sp:
        assert all(iou(s, g) < IOU for g in gt.target_boxes)
    for s, t in itertools.combinations(sp, 2):
        assert iou(s, t) < IOU


def test_detections_sorted_by_score():
    out = run(0.3, "spurious", "low")
    scores = [d["score"] for d in out["detections"]]
    assert scores == sorted(scores, reverse=True)


def test_swap_without_label_raises():
    gt = make_gt()
    pools = make_pools(swap_label=None)
    with pytest.raises(ValueError):
        corrupt(gt, 0.3, "swap", "high", pools, [], IOU, SEEDS)


def test_latin_square_balance():
    # each image (rank) sees each type exactly once across the 3 nonzero rates
    for r in range(12):
        types = [assign_type_band(r, rate)[0] for rate in (0.1, 0.3, 0.5)]
        assert sorted(types) == ["missed", "spurious", "swap"]
    # each rate: types balanced over every 3 consecutive ranks; bands balanced over 6
    for rate in (0.1, 0.3, 0.5):
        tb = [assign_type_band(r, rate) for r in range(6)]
        assert sorted(t for t, _ in tb) == sorted(["missed", "swap", "spurious"] * 2)
        assert sorted(b for t, b in tb if t == "swap") == ["high", "low"]
        assert sorted(b for t, b in tb if t == "spurious") == ["high", "low"]
    assert assign_type_band(3, 0.0) == (None, None)
