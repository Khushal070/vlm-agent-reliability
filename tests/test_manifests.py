"""Checks on the committed manifests (no network)."""
from collections import Counter

import pytest

from vlmtrust.config import MANIFEST_DIR, load_experiment
from vlmtrust.data.build_manifest import _round_robin, load_manifest
from vlmtrust.tools.corruption import assign_type_band

CFG = load_experiment()
DOMAINS = [d for d in ("coco", "aerial", "industrial") if (MANIFEST_DIR / f"{d}.jsonl").exists()]


def test_round_robin_balance_and_no_reuse():
    per = {"a": [1, 2, 3, 4], "b": [2, 5, 6, 7], "c": [8, 9, 1, 10]}
    out = _round_robin(per, ["a", "b", "c"], 9)
    assert [c for c, _ in out] == ["a", "b", "c"] * 3
    items = [i for _, i in out]
    assert len(items) == len(set(items))


@pytest.mark.parametrize("domain", DOMAINS)
def test_manifest_targets_and_order(domain):
    recs = load_manifest(domain)
    lo, hi = CFG["targets_per_image"]["min"], CFG["targets_per_image"]["max"]
    assert len(recs) <= CFG["images_per_domain"]
    assert [r["rank"] for r in recs] == list(range(len(recs)))
    assert len({r["image_id"] for r in recs}) == len(recs)
    for r in recs:
        assert lo <= r["gt_count"] <= hi == 20 and r["gt_count"] == len(r["target_boxes"])
        assert r["width"] % 28 == 0 and r["height"] % 28 == 0
        assert r["width"] * r["height"] <= CFG["image"]["max_pixels"]
        for b in r["target_boxes"]:
            assert 0 <= b[0] <= b[2] <= r["width"] and 0 <= b[1] <= b[3] <= r["height"]


def test_coco_prefixes_class_balanced():
    if "coco" not in DOMAINS:
        pytest.skip()
    recs = load_manifest("coco")
    for n in (30, 60):
        c = Counter(r["target_class"] for r in recs[:n])
        assert set(c.values()) == {n // 3}
    c20 = Counter(r["target_class"] for r in recs[:20])
    assert sorted(c20.values()) == [6, 7, 7]


@pytest.mark.parametrize("domain", DOMAINS)
def test_error_types_balanced_within_class_and_rate(domain):
    recs = load_manifest(domain)
    for rate in (0.1, 0.3, 0.5):
        for cls in {r["target_class"] for r in recs}:
            types = Counter(assign_type_band(r["class_rank"], rate)[0] for r in recs if r["target_class"] == cls)
            assert max(types.values()) - min(types.values()) <= 1
