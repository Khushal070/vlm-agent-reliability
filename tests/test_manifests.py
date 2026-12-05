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
    """First 20 = 7/7/6 and first 30 = 10/10/10. Only 18 boat images pass the small-object rule (D-05b), so the
    60-image set is 21/21/18: round-robin continues with person/car once boats run out."""
    if "coco" not in DOMAINS:
        pytest.skip()
    recs = load_manifest("coco")
    c30 = Counter(r["target_class"] for r in recs[:30])
    assert set(c30.values()) == {10}
    c20 = Counter(r["target_class"] for r in recs[:20])
    assert sorted(c20.values()) == [6, 7, 7]
    c60 = Counter(r["target_class"] for r in recs[:60])
    assert c60 == {"person": 21, "car": 21, "boat": 18}


@pytest.mark.parametrize("domain", DOMAINS)
def test_no_small_targets(domain):
    """Every target box is at least 32x32 px in area at original resolution (COCO small-object definition, D-05b)."""
    for r in load_manifest(domain):
        assert r["min_target_area_orig"] >= CFG["min_target_box_area"]


@pytest.mark.parametrize("domain", DOMAINS)
def test_labels_and_questions_are_digit_free(domain):
    import re

    for r in load_manifest(domain):
        assert not re.search(r"\d", r["question"]) and not re.search(r"\d", r["target_class"])
        assert not any(re.search(r"\d", o["label"]) for o in r["other_objects"])
        assert all(o["label"] != r["target_class"] for o in r["other_objects"])  # nothing else shown as the target


def test_industrial_display_names_and_cap_exclusion():
    if "industrial" not in DOMAINS:
        pytest.skip()
    for r in load_manifest("industrial"):
        assert r["target_class"] == "tube cap" and r["dataset_class"] == "15ml cap"
        assert r["question"] == "How many tube caps are in this image?"
        assert {o["label"] for o in r["other_objects"]} <= {"tube"}


@pytest.mark.parametrize("domain", [d for d in DOMAINS if d != "coco"])
def test_rf100_split_order(domain):
    """Official eval splits first, train only as refill (D-05b)."""
    order = {s: i for i, s in enumerate(CFG["domains"][domain]["splits"])}
    ranks = [order[r["split"]] for r in load_manifest(domain)]
    assert ranks == sorted(ranks)


def test_target_status_rule():
    from vlmtrust.data.build_manifest import target_status

    dcfg = {"exclude_images_with": ["50ml cap"]}
    big, small = {"bbox": [0, 0, 32, 32]}, {"bbox": [0, 0, 31, 33]}   # 1024 vs 1023 px
    assert target_status([big, big], set(), CFG, dcfg) == "ok"
    assert target_status([big, small], set(), CFG, dcfg) == "small_target"
    assert target_status([big, big], {"50ml cap", "15ml tube"}, CFG, dcfg) == "excluded_class:50ml cap"


@pytest.mark.parametrize("domain", DOMAINS)
def test_error_types_balanced_within_class_and_rate(domain):
    recs = load_manifest(domain)
    for rate in (0.1, 0.3, 0.5):
        for cls in {r["target_class"] for r in recs}:
            types = Counter(assign_type_band(r["class_rank"], rate)[0] for r in recs if r["target_class"] == cls)
            assert max(types.values()) - min(types.values()) <= 1
