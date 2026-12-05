"""Tier-2 statistics (D-17, D-32): exact McNemar, Holm, cluster bootstrap determinism and coverage, OLS slope."""
import math

import numpy as np
import pytest

from vlmtrust.metrics.stats import ClusterBootstrap, holm, mcnemar_exact, paired_mcnemar, percentile_ci


def test_mcnemar_exact_known_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 6) == pytest.approx(2 / 64)          # 2 * 0.5^6
    assert mcnemar_exact(1, 9) == pytest.approx(2 * 11 / 1024)   # 2 * (C(10,0)+C(10,1)) / 2^10
    assert mcnemar_exact(9, 1) == mcnemar_exact(1, 9)


def test_holm_matches_hand_computation():
    # sorted p: 0.01 (x3 = 0.03), 0.02 (x2 = 0.04), 0.04 (x1 = 0.04); returned in input order
    assert holm([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])
    assert holm([0.5, 0.6]) == pytest.approx([1.0, 1.0])  # capped at 1, monotone


def test_paired_mcnemar_pairs_on_image_and_rate():
    eps = []
    for i in range(8):
        for rate in (0.3, 0.5):
            eps.append({"domain": "coco", "image_id": f"i{i}", "rate": rate, "strategy": "A", "correct": False})
            eps.append({"domain": "coco", "image_id": f"i{i}", "rate": rate, "strategy": "B", "correct": i < 6})
    row = paired_mcnemar(eps, [("A", "B")], lambda e: e["correct"], "correct")[0]
    assert (row["first_only"], row["second_only"], row["both"], row["neither"]) == (0, 12, 0, 4)
    assert row["n_images"] == 8 and row["p_exact"] == pytest.approx(mcnemar_exact(0, 12))


def test_bootstrap_is_deterministic_and_brackets_the_point():
    ids = [f"i{k}" for k in range(30)]
    rng = np.random.default_rng(0)
    num = {i: float(rng.integers(0, 4)) for i in ids}
    den = {i: 3.0 for i in ids}
    a = ClusterBootstrap(ids, 2000, 0.95, seed=7).ratio(num, den)
    b = ClusterBootstrap(list(reversed(ids)), 2000, 0.95, seed=7).ratio(num, den)
    assert a == b
    assert a["ci_low"] <= a["value"] <= a["ci_high"]
    assert a["value"] == pytest.approx(sum(num.values()) / sum(den.values()))


def test_bootstrap_ratio_with_no_denominator():
    r = ClusterBootstrap(["a", "b"], 100, 0.95, seed=1).ratio({}, {})
    assert math.isnan(r["value"]) and math.isnan(r["ci_low"])


def test_slope_matches_polyfit_and_constant_x_is_undefined():
    rng = np.random.default_rng(1)
    xs, ys, allx, ally = {}, {}, [], []
    for k in range(20):
        x = list(rng.integers(1, 8, size=3).astype(float))
        y = [float(v > 4) for v in x]
        xs[f"i{k}"], ys[f"i{k}"] = x, y
        allx += x
        ally += y
    r = ClusterBootstrap(list(xs), 500, 0.95, seed=3).slope(xs, ys)
    assert r["slope"] == pytest.approx(np.polyfit(allx, ally, 1)[0])
    assert r["ci_low"] <= r["slope"] <= r["ci_high"]
    flat = ClusterBootstrap(["a", "b"], 50, 0.95, seed=3).slope({"a": [2.0], "b": [2.0]}, {"a": [1.0], "b": [0.0]})
    assert math.isnan(flat["slope"]) and flat["undefined_resamples"] == 50


def test_percentile_ci_drops_nan():
    assert percentile_ci(np.array([np.nan, 1.0, 2.0, 3.0]), 0.5) == (1.0, 2.0)


def test_ratio_diff_is_paired_on_the_same_resampled_images():
    """D-34: difference of two ratios over the same resampled images. Equal per-image ratios give a zero-width CI at 0,
    which unpaired resampling would not; the point value is the plain difference; an empty denominator is undefined."""
    ids = [f"i{k}" for k in range(20)]
    rng = np.random.default_rng(1)
    num = {i: float(rng.integers(0, 3)) for i in ids}
    den = {i: 2.0 for i in ids}
    b = ClusterBootstrap(ids, 2000, 0.95, seed=3)
    same = b.ratio_diff(num, den, num, den)
    assert same["value"] == 0 and same["ci_low"] == 0 and same["ci_high"] == 0 and same["undefined_resamples"] == 0
    num2 = {i: 2.0 - v for i, v in num.items()}
    d = b.ratio_diff(num, den, num2, den)
    assert d["value"] == pytest.approx(sum(num.values()) / 40 - sum(num2.values()) / 40)
    assert d["ci_low"] <= d["value"] <= d["ci_high"]
    # one denominator held by a single image: resamples that miss it are undefined, dropped and counted
    part = b.ratio_diff(num, den, {"i0": 1.0}, {"i0": 1.0})
    assert part["undefined_resamples"] > 0 and part["value"] == pytest.approx(sum(num.values()) / 40 - 1)
    assert math.isnan(b.ratio_diff(num, den, {}, {})["value"])
