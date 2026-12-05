"""Image subsets for the H1 analysis (D-05b, D-25).

Primary H1 x-axis: |tool count - GT| (the episode's discrepancy, = k for the simulated tool). Nominal and realized rate are
secondary axes. Because k = max(1, round_half_up(rate * n)) (D-08), an image with few targets can get the same k at
several nominal rates (n = 2 gives k = 1 at 10%, 30% and 50%). For such images the nominal rate is not a graded error
level, so nominal-rate calibration slopes are ALSO computed on the "graded-k" subset: images whose nonzero rates give
pairwise distinct k. Both are reported side by side, each with its n_images.
"""
from __future__ import annotations

from vlmtrust.tools.corruption import n_corrupt


def distinct_k(gt_count: int, rates: list[float]) -> int:
    """Number of distinct corruption counts k over the nonzero nominal rates for an image with gt_count targets."""
    return len({n_corrupt(r, gt_count) for r in rates if r > 0})


def graded_k_image_ids(recs: list[dict], rates: list[float]) -> set[str]:
    """Images whose nonzero rates all give different k (3 distinct k for rates 10/30/50%): the sensitivity subset."""
    n_levels = len([r for r in rates if r > 0])
    return {r["image_id"] for r in recs if distinct_k(r["gt_count"], rates) == n_levels}
