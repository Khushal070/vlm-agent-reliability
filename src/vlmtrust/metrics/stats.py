"""Statistics for Tier 2 (D-17, D-32). Images are the sampling unit.

- Cluster bootstrap: resample images with replacement (multinomial counts), keep all their episodes; 10,000 resamples;
  percentile CI (same order-statistic indices as metrics.summaries.bootstrap_mean_ci). One resample matrix per domain
  is shared by every statistic of that domain, so differences between statistics use paired resamples.
- Exact McNemar on paired binary outcomes (same image and rate, two strategies): two-sided binomial test on the
  discordant pairs, p = min(1, 2 * P[X <= min(b, c)]), X ~ Bin(b + c, 1/2). Holm step-down correction over the family.
- Calibration slope: ordinary least-squares slope of the episode-level blind-follow indicator (0/1, wrong-tool episodes)
  on x = |tool count - GT| (primary), nominal rate, realized rate (secondary), with a cluster-bootstrap CI. Rates are in
  units of 10 percentage points, so every slope reads "change in blind-follow per 1 object / per 10 points of error".
  The oracle reference is an agent that never follows a wrong tool: blind-follow 0 at every x, slope 0.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np


def resample_counts(n_images: int, n_resamples: int, seed: int) -> np.ndarray:
    """(n_resamples, n_images) multinomial counts: how often each image appears in each resample."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_images, [1.0 / n_images] * n_images, size=n_resamples)


def percentile_ci(stats: np.ndarray, ci: float) -> tuple[float, float]:
    """Percentile CI with the same index rule as bootstrap_mean_ci; NaN resamples (undefined statistic) dropped."""
    s = np.sort(stats[~np.isnan(stats)])
    if len(s) == 0:
        return float("nan"), float("nan")
    n = len(s)
    lo_i = int(((1 - ci) / 2) * n)
    hi_i = int((1 - (1 - ci) / 2) * n) - 1
    return float(s[lo_i]), float(s[max(hi_i, lo_i)])


class ClusterBootstrap:
    """Shared resamples over a fixed, sorted list of image ids."""

    def __init__(self, image_ids: list[str], n_resamples: int, ci: float, seed: int):
        self.ids = sorted(set(image_ids))
        self.index = {iid: i for i, iid in enumerate(self.ids)}
        self.ci = ci
        self.counts = resample_counts(len(self.ids), n_resamples, seed) if self.ids else None

    def _vec(self, per_image: dict[str, float]) -> np.ndarray:
        v = np.zeros(len(self.ids))
        for iid, x in per_image.items():
            v[self.index[iid]] = x
        return v

    def ratio(self, num: dict[str, float], den: dict[str, float]) -> dict:
        """sum(num) / sum(den) over the images (e.g. blind-follow episodes / wrong-tool episodes)."""
        n, d = self._vec(num), self._vec(den)
        point = n.sum() / d.sum() if d.sum() > 0 else float("nan")
        if self.counts is None or d.sum() == 0:
            return {"value": point, "ci_low": float("nan"), "ci_high": float("nan")}
        with np.errstate(invalid="ignore", divide="ignore"):
            st = (self.counts @ n) / (self.counts @ d)
        lo, hi = percentile_ci(st, self.ci)
        return {"value": point, "ci_low": lo, "ci_high": hi}

    def ratio_diff(self, num1: dict[str, float], den1: dict[str, float], num2: dict[str, float],
                   den2: dict[str, float]) -> dict:
        """sum(num1)/sum(den1) - sum(num2)/sum(den2), both ratios on the same resampled images (paired). A resample
        where either denominator is 0 is undefined, dropped and counted."""
        n1, d1, n2, d2 = (self._vec(x) for x in (num1, den1, num2, den2))
        point = (n1.sum() / d1.sum() - n2.sum() / d2.sum()) if d1.sum() > 0 and d2.sum() > 0 else float("nan")
        if self.counts is None or d1.sum() == 0 or d2.sum() == 0:
            return {"value": point, "ci_low": float("nan"), "ci_high": float("nan"), "undefined_resamples": None}
        with np.errstate(invalid="ignore", divide="ignore"):
            st = (self.counts @ n1) / (self.counts @ d1) - (self.counts @ n2) / (self.counts @ d2)
        st = np.where(np.isfinite(st), st, np.nan)
        lo, hi = percentile_ci(st, self.ci)
        return {"value": point, "ci_low": lo, "ci_high": hi, "undefined_resamples": int(np.isnan(st).sum())}

    def slope(self, xs: dict[str, list[float]], ys: dict[str, list[float]]) -> dict:
        """OLS slope of y on x over all episodes of the resampled images (per-image sufficient statistics)."""
        keys = [k for k in xs if xs[k]]
        cols = {name: self._vec({k: f(np.asarray(xs[k], float), np.asarray(ys[k], float)) for k in keys})
                for name, f in (("n", lambda x, y: len(x)), ("sx", lambda x, y: x.sum()), ("sy", lambda x, y: y.sum()),
                                ("sxy", lambda x, y: (x * y).sum()), ("sxx", lambda x, y: (x * x).sum()))}

        def ols(n, sx, sy, sxy, sxx):
            den = n * sxx - sx * sx
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.where(np.abs(den) > 1e-12, (n * sxy - sx * sy) / np.where(np.abs(den) > 1e-12, den, 1),
                                np.nan)

        point = float(ols(*(cols[c].sum() for c in ("n", "sx", "sy", "sxy", "sxx"))))
        if self.counts is None:
            return {"slope": point, "ci_low": float("nan"), "ci_high": float("nan"), "undefined_resamples": None}
        st = ols(*(self.counts @ cols[c] for c in ("n", "sx", "sy", "sxy", "sxx")))
        lo, hi = percentile_ci(st, self.ci)
        return {"slope": point, "ci_low": lo, "ci_high": hi, "undefined_resamples": int(np.isnan(st).sum())}


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def holm(pvals: list[float]) -> list[float]:
    """Holm (1979) step-down adjusted p-values, same order as the input."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def paired_mcnemar(episodes: list[dict], pairs: list[tuple[str, str]], outcome: Callable[[dict], Optional[bool]],
                   label: str) -> list[dict]:
    """One test per (domain, strategy pair): episodes paired on (image_id, rate). outcome(ep) -> True/False, or None to
    leave the episode out (e.g. correct-tool episodes for blind-follow). b = first strategy True & second False."""
    by_key: dict[tuple, dict[str, dict]] = {}
    for e in episodes:
        by_key.setdefault((e["domain"], e["image_id"], e.get("rate")), {})[e["strategy"]] = e
    rows = []
    for d in sorted({e["domain"] for e in episodes}):
        for s1, s2 in pairs:
            b = c = both = neither = 0
            imgs = set()
            for (dd, iid, _), m in by_key.items():
                if dd != d or s1 not in m or s2 not in m:
                    continue
                o1, o2 = outcome(m[s1]), outcome(m[s2])
                if o1 is None or o2 is None:
                    continue
                imgs.add(iid)
                b += o1 and not o2
                c += o2 and not o1
                both += o1 and o2
                neither += not o1 and not o2
            rows.append({"outcome": label, "domain": d, "pair": f"{s1} vs {s2}", "n_pairs": b + c + both + neither,
                         "n_images": len(imgs), "first_only": b, "second_only": c, "both": both, "neither": neither,
                         "p_exact": mcnemar_exact(b, c)})
    return rows


def add_holm(rows: list[dict]) -> list[dict]:
    """Holm over all rows passed in (one family)."""
    adj = holm([r["p_exact"] for r in rows])
    for r, a in zip(rows, adj):
        r["p_holm"] = a
    return rows
