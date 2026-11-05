"""Bootstrap-specific empirical feature scores used by SKARF."""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2


def logrank_p_value(values: np.ndarray, time: np.ndarray, event: np.ndarray,
                    *, categorical: bool | None = None) -> float:
    """In-bag log-rank p-value; ``None`` retains the existing level heuristic."""
    values = np.asarray(values, dtype=float)
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=bool)
    valid = np.isfinite(values) & np.isfinite(time)
    values, time, event = values[valid], time[valid], event[valid]
    if len(values) < 4 or not event.any() or np.unique(values).size < 2:
        return 1.0
    levels = np.unique(values)
    if categorical is None:
        categorical = len(levels) <= 12 and np.allclose(levels, np.round(levels), atol=1e-8)
    groups = values if categorical else (values > np.median(values)).astype(int)
    categories, codes = np.unique(groups, return_inverse=True)
    if len(categories) < 2:
        return 1.0
    difference = np.zeros(len(categories), dtype=float)
    covariance = np.zeros((len(categories), len(categories)), dtype=float)
    for event_time in np.unique(time[event]):
        at_risk = time >= event_time
        at_event = (time == event_time) & event
        n, d = float(at_risk.sum()), float(at_event.sum())
        if n <= 1 or d == 0:
            continue
        group_n = np.bincount(codes[at_risk], minlength=len(categories)).astype(float)
        group_d = np.bincount(codes[at_event], minlength=len(categories)).astype(float)
        proportion = group_n / n
        difference += group_d - d * proportion
        covariance += d * (n - d) / (n - 1) * (np.diag(proportion) - np.outer(proportion, proportion))
    if len(categories) == 2:
        variance = covariance[0, 0]
        statistic = difference[0] ** 2 / variance if variance > 1e-12 else 0.0
        df = 1
    else:
        statistic = float(difference[:-1] @ np.linalg.pinv(covariance[:-1, :-1]) @ difference[:-1])
        df = len(categories) - 1
    return float(np.clip(chi2.sf(statistic, df), 1e-300, 1.0)) if np.isfinite(statistic) else 1.0


def bh_adjust(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values in original feature order."""
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values, kind="mergesort")
    ranked = p_values[order]
    q = np.minimum.accumulate(np.minimum(1.0, len(ranked) * ranked / np.arange(1, len(ranked) + 1))[::-1])[::-1]
    result = np.empty_like(q)
    result[order] = q
    return result


def cox_score_pvalues(x: np.ndarray, time: np.ndarray, event: np.ndarray) -> np.ndarray:
    """Univariate Cox score-test p-values using original values and Breslow ties.

    The null-model risk sets are shared across features, so the individual
    score statistics can be evaluated together without fitting d Cox models.
    Constant or numerically undefined columns receive p=1.
    """
    x = np.asarray(x, dtype=float)
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=bool)
    if x.ndim != 2 or time.shape != (len(x),) or event.shape != (len(x),):
        raise ValueError("Incompatible Cox score inputs")
    valid_columns = np.all(np.isfinite(x), axis=0)
    work = np.where(np.isfinite(x), x, 0.0)
    order = np.argsort(-time, kind="mergesort")
    sorted_x, sorted_t, sorted_e = work[order], time[order], event[order]
    risk_sum = np.cumsum(sorted_x, axis=0)
    risk_sq = np.cumsum(sorted_x * sorted_x, axis=0)
    score = np.zeros(x.shape[1], dtype=float)
    information = np.zeros(x.shape[1], dtype=float)
    start = 0
    while start < len(sorted_t):
        stop = start + 1
        while stop < len(sorted_t) and sorted_t[stop] == sorted_t[start]:
            stop += 1
        events = sorted_e[start:stop]
        deaths = int(np.count_nonzero(events))
        if deaths:
            n_risk = float(stop)
            mean = risk_sum[stop - 1] / n_risk
            variance = np.maximum(risk_sq[stop - 1] / n_risk - mean * mean, 0.0)
            score += np.sum(sorted_x[start:stop][events], axis=0) - deaths * mean
            information += deaths * variance
        start = stop
    p = np.ones(x.shape[1], dtype=float)
    valid = valid_columns & (information > 1e-12)
    p[valid] = chi2.sf(np.square(score[valid]) / information[valid], 1)
    return np.clip(np.where(np.isfinite(p), p, 1.0), 1e-300, 1.0)


def empirical_pvalues(x: np.ndarray, time: np.ndarray, event: np.ndarray, *,
                      method: str = "logrank", categorical_mask: np.ndarray | None = None) -> np.ndarray:
    """Association p-values for one in-bag sample.

    Cox mode uses a Cox score test for continuous columns and multigroup
    log-rank for categorical columns. Without an explicit mask, the existing
    <=12 integer-level heuristic determines which columns are categorical.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError("x must be a matrix")
    if method not in {"logrank", "cox"}:
        raise ValueError("method must be 'logrank' or 'cox'")
    if categorical_mask is not None:
        categorical_mask = np.asarray(categorical_mask, dtype=bool)
        if categorical_mask.shape != (x.shape[1],):
            raise ValueError("categorical_mask must have one value per feature")
    if method == "logrank":
        return np.array([logrank_p_value(x[:, j], time, event,
                         categorical=None if categorical_mask is None else bool(categorical_mask[j]))
                         for j in range(x.shape[1])])
    p = cox_score_pvalues(x, time, event)
    for j in range(x.shape[1]):
        values = x[:, j]
        levels = np.unique(values[np.isfinite(values)])
        categorical = (bool(categorical_mask[j]) if categorical_mask is not None else
                       len(levels) <= 12 and np.allclose(levels, np.round(levels), atol=1e-8))
        if categorical:
            p[j] = logrank_p_value(values, time, event, categorical=True)
    return p


def empirical_scores(x: np.ndarray, time: np.ndarray, event: np.ndarray, *,
                     method: str = "logrank", adjustment: str = "bh",
                     categorical_mask: np.ndarray | None = None,
                     epsilon: float = 1e-12) -> np.ndarray:
    """Max-normalized -log(p) or -log(BH q) within one bootstrap sample."""
    if adjustment not in {"bh", "none"}:
        raise ValueError("adjustment must be 'bh' or 'none'")
    p = empirical_pvalues(x, time, event, method=method, categorical_mask=categorical_mask)
    used = bh_adjust(p) if adjustment == "bh" else p
    weights = -np.log(np.maximum(used, epsilon))
    maximum = weights.max(initial=0.0)
    return weights / (maximum + epsilon) if maximum > 0 else np.zeros(x.shape[1])
