"""Bootstrap and test primitives for the final analysis (D-43 section 3).

The committed vlmtrust.metrics.stats.ClusterBootstrap returns only a point and a percentile CI. The tests of D-43 also
need the resampled statistics themselves (bootstrap p-values, contrasts between domains), so the functions here
compute the same statistics on the same resample matrix (boot.counts) and return the array. Their CIs equal the
committed methods' CIs exactly (tests/test_final.py).

- Bootstrap test (D-43): p = min(1, 2 (1 + m) / (B + 1)), m = the smaller of #(stat <= null) and #(stat >= null), B =
  resamples where the statistic is defined (undefined ones are dropped and counted).
- Between-domain contrast: the two domains' matrices are independent; the contrast is taken resample by resample.
- McNemar with a cluster check: the committed exact McNemar on the discordant pairs, plus the paired cluster-bootstrap
  difference (first minus second) on the same pairs with its CI and bootstrap p.
- Cell labels: consistent / contradicting / inconclusive; verdict supported / contradicted / mixed (no scores).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Callable, Iterable, Optional

import numpy as np

from vlmtrust.config import stable_seed
from vlmtrust.metrics.stats import ClusterBootstrap, holm, mcnemar_exact, percentile_ci

ALPHA = 0.05  # D-43 section 3: assumption 4, the conventional level


def make_boot(ids: Iterable[str], cfg: dict, *seed_parts) -> ClusterBootstrap:
    """Shared resample matrix over the sorted ids, seed stable_seed("bootstrap", "tier2", *seed_parts)."""
    return ClusterBootstrap(sorted(set(ids)), cfg["stats"]["bootstrap_resamples"], cfg["stats"]["ci_level"],
                            stable_seed("bootstrap", "tier2", *seed_parts))


def _finite(a: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(a), a, np.nan)


def ratio_arr(boot: ClusterBootstrap, num: dict, den: dict) -> tuple[float, np.ndarray]:
    """sum(num) / sum(den) over clusters; NaN where a resample has no denominator."""
    n, d = boot._vec(num), boot._vec(den)
    point = float(n.sum() / d.sum()) if d.sum() > 0 else float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        arr = (boot.counts @ n) / (boot.counts @ d)
    return point, _finite(arr)


def diff_arr(boot: ClusterBootstrap, num1: dict, den1: dict, num2: dict, den2: dict) -> tuple[float, np.ndarray]:
    """Paired difference of two ratios on the same resampled clusters (committed ratio_diff, with the array)."""
    p1, a1 = ratio_arr(boot, num1, den1)
    p2, a2 = ratio_arr(boot, num2, den2)
    return p1 - p2, a1 - a2


def slope_arr(boot: ClusterBootstrap, xs: dict[str, list[float]], ys: dict[str, list[float]]) -> tuple[float, np.ndarray]:
    """OLS slope of y on x over all observations of the resampled clusters (committed slope, with the array)."""
    keys = [k for k in xs if xs[k]]
    cols = {}
    for name, f in (("n", lambda x, y: len(x)), ("sx", lambda x, y: x.sum()), ("sy", lambda x, y: y.sum()),
                    ("sxy", lambda x, y: (x * y).sum()), ("sxx", lambda x, y: (x * x).sum())):
        cols[name] = boot._vec({k: f(np.asarray(xs[k], float), np.asarray(ys[k], float)) for k in keys})

    def ols(n, sx, sy, sxy, sxx):
        den = n * sxx - sx * sx
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(np.abs(den) > 1e-12, (n * sxy - sx * sy) / np.where(np.abs(den) > 1e-12, den, 1), np.nan)

    point = float(ols(*(cols[c].sum() for c in ("n", "sx", "sy", "sxy", "sxx"))))
    arr = ols(*(boot.counts @ cols[c] for c in ("n", "sx", "sy", "sxy", "sxx")))
    return point, _finite(np.asarray(arr, float))


def boot_p(arr: np.ndarray, null: float = 0.0) -> tuple[float, int, int]:
    """(p, B defined, n undefined). p = min(1, 2 (1 + m) / (B + 1)) (D-43 section 3)."""
    s = arr[~np.isnan(arr)]
    B = len(s)
    if B == 0:
        return float("nan"), 0, int(len(arr))
    m = min(int((s <= null).sum()), int((s >= null).sum()))
    return min(1.0, 2 * (1 + m) / (B + 1)), B, int(len(arr) - B)


def summarize(point: float, arr: np.ndarray, ci: float, null: Optional[float] = 0.0) -> dict:
    lo, hi = percentile_ci(arr, ci)
    out = {"value": point, "ci_low": lo, "ci_high": hi, "undefined_resamples": int(np.isnan(arr).sum())}
    if null is not None:
        p, B, _ = boot_p(arr, null)
        out.update({"p_boot": p, "B_defined": B, "null": null})
    return out


def per_cluster(eps: list[dict], pred: Callable[[dict], float], key: str = "cluster") -> tuple[dict, dict]:
    """num[c] = sum of pred over the cluster's episodes, den[c] = their count."""
    num, den = defaultdict(float), defaultdict(float)
    for e in eps:
        den[e[key]] += 1
        num[e[key]] += float(pred(e))
    return num, den


def rate(boot: ClusterBootstrap, eps: list[dict], pred, null: Optional[float] = None, key: str = "cluster") -> dict:
    if not eps:
        return {"value": None, "ci_low": None, "ci_high": None, "n": 0, "n_clusters": 0}
    num, den = per_cluster(eps, pred, key)
    p, a = ratio_arr(boot, num, den)
    out = summarize(p, a, boot.ci, null)
    out.update({"n": len(eps), "n_clusters": len(den), "k": int(round(sum(num.values())))})
    return out


def rate_diff(boot: ClusterBootstrap, eps1: list[dict], pred1, eps2: list[dict], pred2, null: Optional[float] = 0.0,
              key: str = "cluster") -> dict:
    """rate(pred1 over eps1) - rate(pred2 over eps2) on the same resampled clusters."""
    if not eps1 or not eps2:
        return {"value": None, "ci_low": None, "ci_high": None, "p_boot": None}
    n1, d1 = per_cluster(eps1, pred1, key)
    n2, d2 = per_cluster(eps2, pred2, key)
    p, a = diff_arr(boot, n1, d1, n2, d2)
    return summarize(p, a, boot.ci, null)


def rate_arr(boot: ClusterBootstrap, eps: list[dict], pred, key: str = "cluster") -> tuple[float, np.ndarray]:
    num, den = per_cluster(eps, pred, key)
    return ratio_arr(boot, num, den)


def between(boot_a: ClusterBootstrap, eps_a: list[dict], boot_b: ClusterBootstrap, eps_b: list[dict], pred,
            null: float = 0.0, key: str = "cluster") -> dict:
    """rate on domain a minus rate on domain b, resample by resample across the two (independent) matrices."""
    pa, aa = rate_arr(boot_a, eps_a, pred, key)
    pb, ab = rate_arr(boot_b, eps_b, pred, key)
    out = summarize(pa - pb, aa - ab, boot_a.ci, null)
    out.update({"value_a": pa, "value_b": pb, "n_a": len(eps_a), "n_b": len(eps_b)})
    return out


def mcnemar_cluster(pairs: list[tuple[str, bool, bool]], boot: Optional[ClusterBootstrap]) -> dict:
    """pairs: (cluster, outcome first, outcome second). Exact McNemar (committed) and, if boot is given, the paired
    cluster-bootstrap difference first - second with its CI and bootstrap p (D-43 section 3)."""
    b = sum(1 for _, o1, o2 in pairs if o1 and not o2)
    c = sum(1 for _, o1, o2 in pairs if o2 and not o1)
    both = sum(1 for _, o1, o2 in pairs if o1 and o2)
    out = {"n_pairs": len(pairs), "n_clusters": len({p[0] for p in pairs}), "first_only": b, "second_only": c,
           "both": both, "neither": len(pairs) - b - c - both, "p_exact": mcnemar_exact(b, c),
           "rate_first": (b + both) / len(pairs) if pairs else None,
           "rate_second": (c + both) / len(pairs) if pairs else None,
           "diff": (b - c) / len(pairs) if pairs else None}
    if boot is not None and pairs:
        num1, num2, den = defaultdict(float), defaultdict(float), defaultdict(float)
        for cl, o1, o2 in pairs:
            den[cl] += 1
            num1[cl] += float(o1)
            num2[cl] += float(o2)
        p, a = diff_arr(boot, num1, den, num2, den)
        s = summarize(p, a, boot.ci, 0.0)
        out.update({"diff_ci_low": s["ci_low"], "diff_ci_high": s["ci_high"], "p_boot": s["p_boot"],
                    "B_defined": s["B_defined"]})
    return out


def add_family(rows: list[dict], family: str, both: bool = False) -> list[dict]:
    """Holm within the family (D-43 section 3). p_raw is the test's p. both=True: McNemar rows with a cluster check,
    where the row is significant only if both Holm decisions say so; a disagreement is flagged."""
    ps = [r["p_raw"] for r in rows]
    adj = holm([1.0 if (p is None or p != p) else p for p in ps])
    if both:
        adj_b = holm([1.0 if (r.get("p_boot") is None or r["p_boot"] != r["p_boot"]) else r["p_boot"] for r in rows])
    for i, r in enumerate(rows):
        r["family"] = family
        r["family_size"] = len(rows)
        r["p_holm"] = adj[i]
        if both:
            r["p_boot_holm"] = adj_b[i]
            sig_m, sig_b = adj[i] < ALPHA, adj_b[i] < ALPHA
            r["significant"] = sig_m and sig_b
            r["mcnemar_cluster_disagree"] = sig_m != sig_b
        else:
            r["significant"] = adj[i] < ALPHA
    return rows


def label(estimate: Optional[float], significant: bool, predicted: str) -> str:
    """predicted: '+' or '-'. consistent = significant in the predicted direction; contradicting = significant in the
    opposite direction; inconclusive otherwise (D-43 section 3)."""
    if not significant or estimate is None or estimate != estimate or estimate == 0:
        return "inconclusive"
    up = estimate > 0
    return "consistent" if up == (predicted == "+") else "contradicting"


def verdict(labels: list[str]) -> dict:
    n = {k: sum(1 for x in labels if x == k) for k in ("consistent", "contradicting", "inconclusive")}
    if labels and n["consistent"] == len(labels):
        v = "supported"
    elif labels and n["contradicting"] == len(labels):
        v = "contradicted"
    else:
        v = "mixed"
    return {"verdict": v, **n, "n_cells": len(labels)}


def fmt_p(p: Optional[float]) -> Optional[float]:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return None
    return float(f"{p:.4g}")


def r4(x) -> Optional[float]:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return round(float(x), 4)
