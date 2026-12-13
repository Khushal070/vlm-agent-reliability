"""OWLv2 threshold calibration (D-29): held-out set never overlaps a manifest, passes the manifest filters, and the
grid / choice / ignore-region rules behave as documented."""
from collections import Counter

import pytest

from vlmtrust.config import load_experiment
from vlmtrust.detectors.calibrate_owlv2 import choose, count_at, grid, sweep
from vlmtrust.detectors.calibration_set import CALIB_DIR, load_calibration, manifest_ids

CFG = load_experiment()
LO, HI = CFG["targets_per_image"]["min"], CFG["targets_per_image"]["max"]
MIN_AREA = CFG["min_target_box_area"]

needs_set = pytest.mark.skipif(not (CALIB_DIR / "coco.jsonl").exists(), reason="calibration set not built")


@needs_set
@pytest.mark.parametrize("domain", ["coco", "aerial", "industrial"])
def test_calibration_set_never_overlaps_a_manifest(domain):
    recs = load_calibration(domain)
    ids = [r["image_id"] for r in recs]
    assert len(ids) == len(set(ids))
    assert not set(ids) & manifest_ids()


@needs_set
@pytest.mark.parametrize("domain", ["coco", "aerial", "industrial"])
def test_status_matches_the_manifest_filters(domain):
    for r in load_calibration(domain):
        assert len(r["target_boxes"]) == r["gt_count"] == len(r["target_areas_orig"])
        in_range = LO <= r["gt_count"] <= HI
        big = min(r["target_areas_orig"]) >= MIN_AREA
        parts = r["calib_status"].split("+")
        assert (r["calib_status"] == "ok") == (in_range and big)
        assert ("count_out_of_range" in parts) == (not in_range)
        assert ("small_target" in parts) == (not big)


@needs_set
def test_calibration_counts():
    coco, ind, aer = (load_calibration(d) for d in ("coco", "industrial", "aerial"))
    assert len(coco) == 60 and all(r["calib_status"] == "ok" for r in coco)
    assert Counter(r["target_class"] for r in coco) == {"person": 20, "car": 20, "boat": 20}
    assert len(ind) == 30 and all(r["calib_status"] == "ok" for r in ind)
    # single-cap rule: the only "tube cap" boxes are the 15ml caps being counted
    assert all(r["dataset_class"] == "15ml cap" for r in ind)
    assert all(o["label"] != "tube cap" for r in ind for o in r["other_objects"])
    # aerial: no non-manifest image passes the filters (D-29); all candidates kept for the ignore-region option
    assert len(aer) == 287 and not any(r["calib_status"] == "ok" for r in aer)


def test_grid_spans_observed_range():
    assert grid(0.05, 0.01) == [0.01, 0.02, 0.03, 0.04, 0.05]
    assert grid(0.054, 0.01)[-1] == 0.05


def _rows(tied, grid_pts, worse=()):
    """Sweep rows on a 0.01 grid: tied thresholds share the best exact + MAE; `worse` ties on exact, has higher MAE."""
    out = []
    for t in grid_pts:
        if t in tied:
            out.append({"threshold": t, "exact": 0.6, "mae": 0.9})
        elif t in worse:
            out.append({"threshold": t, "exact": 0.6, "mae": 1.2})
        else:
            out.append({"threshold": t, "exact": 0.4, "mae": 2.0})
    return out


G = [round(0.01 * i, 2) for i in range(1, 31)]


def test_choose_takes_middle_of_largest_contiguous_tied_interval():
    rows = _rows({0.10, 0.11, 0.12, 0.20, 0.21}, G)
    assert choose(rows) == (0.11, [0.10, 0.11, 0.12, 0.20, 0.21], [0.10, 0.11, 0.12])


def test_choose_exact_first_then_mae_and_a_worse_mae_point_breaks_the_interval():
    # 0.13 ties on exact accuracy but has a higher MAE, so it splits 0.10-0.17 into 0.10-0.12 and 0.14-0.17;
    # the longer interval has 4 points -> upper middle 0.16
    rows = _rows({0.10, 0.11, 0.12, 0.14, 0.15, 0.16, 0.17}, G, worse={0.13})
    assert choose(rows)[0] == 0.16 and choose(rows)[2] == [0.14, 0.15, 0.16, 0.17]
    # exact accuracy comes first: the only point with the best exact accuracy wins, whatever its MAE
    assert choose(_rows(set(), G, worse={0.05}))[0] == 0.05


def test_choose_even_interval_takes_upper_middle_and_equal_intervals_take_the_higher():
    assert choose(_rows({0.10, 0.11, 0.12, 0.13}, G))[0] == 0.12
    assert choose(_rows({0.10, 0.11, 0.12, 0.20, 0.21, 0.22}, G))[0] == 0.21
    assert choose(list(reversed(_rows({0.10, 0.11, 0.12}, G))))[0] == 0.11  # row order does not matter


def test_count_at_ignore_regions_and_sweep():
    kept = [([0, 0, 40, 40], 0.9, "airplane"), ([100, 100, 110, 110], 0.6, "airplane"),
            ([200, 200, 240, 240], 0.3, "airplane"), ([0, 0, 40, 40], 0.8, "helicopter")]
    assert count_at(kept, 0.25, "airplane") == 3
    # the 10x10 box sits on an ignored small GT box -> not counted (COCO area-range evaluation)
    assert count_at(kept, 0.25, "airplane", ignore_boxes=[[100, 100, 111, 111]]) == 2
    items = [{"kept": kept, "target": "airplane", "gt": 2}]
    rows = sweep(items, [0.25, 0.5, 0.95])
    assert [r["exact"] for r in rows] == [0.0, 1.0, 0.0]
    assert [r["mean_signed_error"] for r in rows] == [1.0, 0.0, -2.0]


@needs_set
def test_aerial_ignore_small_set_keeps_every_other_filter():
    from vlmtrust.detectors.calibrate_owlv2 import ignore_small_recs

    recs = ignore_small_recs(load_calibration("aerial"), CFG)
    assert len(recs) == 64
    for r in recs:
        counted = sum(a >= MIN_AREA for a in r["target_areas_orig"])
        assert LO <= r["gt_count"] <= HI and LO <= counted <= HI and counted < r["gt_count"]


def test_frozen_thresholds_are_the_calibration_output():
    """The served thresholds (experiment.yaml) must be exactly what the committed calibration chose
    (results/owlv2_calibration/chosen.json) and what the main freeze recorded (configs/frozen_m2.json); a hand edit of
    any of the three fails here (D-29, D-31)."""
    import json

    from vlmtrust.config import ROOT
    from vlmtrust.run.freeze import FREEZE_PATH

    chosen_p = ROOT / "results" / "owlv2_calibration" / "chosen.json"
    if not chosen_p.exists() or not FREEZE_PATH.exists():
        pytest.skip("calibration output or freeze file not present")
    chosen = json.loads(chosen_p.read_text(encoding="utf-8"))["domains"]
    frozen = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))["settings"]["owlv2"]
    served = CFG["detectors"]["owlv2"]["thresholds"]
    for d in ("coco", "aerial", "industrial"):
        assert served[d] == chosen[d]["threshold"], d
        assert frozen["domains"][d]["threshold"] == served[d], d
    assert chosen["aerial"]["option"] == CFG["detectors"]["owlv2"]["calibration"]["aerial_option"]
    assert frozen["nms_iou"] == CFG["detectors"]["owlv2"]["nms_iou"] == 0.5
