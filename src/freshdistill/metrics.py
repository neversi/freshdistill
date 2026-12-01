"""Evaluation metrics: macro-F1, calibration, ordinal conformal sets, AUC and threshold accuracy."""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from scipy.stats import beta, rankdata
from sklearn.metrics import cohen_kappa_score


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature in [0.05, 20] that minimises the NLL of `logits` (temperature scaling)."""
    idx = np.arange(len(y))
    result = minimize_scalar(
        lambda t: -log_softmax(logits / np.exp(t), axis=1)[idx, y].mean(),
        bounds=(np.log(0.05), np.log(20)),
        method="bounded",
    )
    return float(np.exp(result.x))


def macro_f1(y: np.ndarray, pred: np.ndarray, k: int = 8) -> float:
    """Macro-F1 over `k` classes; classes absent from both y and pred score 0."""
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    return float(np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)))


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 15) -> Iterator[tuple[float, float, int]]:
    """(mean confidence, accuracy, count) per non-empty confidence bin."""
    pred, conf = p.argmax(1), p.max(1)
    index = np.minimum((conf * bins).astype(int), bins - 1)
    for k in range(bins):
        mask = index == k
        if mask.any():
            yield conf[mask].mean(), (pred[mask] == y[mask]).mean(), mask.sum()


def metrics(logits: np.ndarray, y: np.ndarray, temp: float = 1.0) -> dict[str, float]:
    """8-class accuracy/F1, rotten recall, ripeness-stage error (MAE, QWK), ECE and NLL."""
    p = softmax(logits / temp, axis=1)
    yhat = p.argmax(1)
    true_stage, stage = y % 4, yhat % 4
    rotten = true_stage == 3
    return dict(
        acc8=np.mean(y == yhat),
        f1_8=macro_f1(y, yhat),
        rotten_recall=np.mean(stage[rotten] == 3) if rotten.any() else np.nan,
        rotten_as_fresh=np.mean(stage[rotten] <= 1) if rotten.any() else np.nan,
        stage_mae=np.abs(stage - true_stage).mean(),
        qwk=cohen_kappa_score(true_stage, stage, weights="quadratic"),
        ece15=sum(abs(c - a) * n for c, a, n in reliability(p, y)) / len(y),
        nll=-log_softmax(logits / temp, axis=1)[np.arange(len(y)), y].mean(),
    )


def ordinal_scores(logits: np.ndarray, temp: float) -> np.ndarray:
    """Conformal score per class: cumulative stage mass before the class joins a contiguous set grown from the mode."""
    p = softmax(logits / temp, axis=1).reshape(-1, 2, 4)
    fruit = p.sum(2).argmax(1)
    q = p[np.arange(len(fruit)), fruit]
    q = q / q.sum(1, keepdims=True)
    scores = np.full((len(q), 8), np.inf)
    for i, row in enumerate(q):
        lo = hi = int(row.argmax())
        scores[i, fruit[i] * 4 + lo] = 0.0
        mass = row[lo]
        for _ in range(3):
            left = row[lo - 1] if lo > 0 else -1
            right = row[hi + 1] if hi < 3 else -1
            if left >= right:
                lo -= 1
                stage = lo
            else:
                hi += 1
                stage = hi
            scores[i, fruit[i] * 4 + stage] = mass
            mass += row[stage]
    return scores


def conformal(
    logits_cal, y_cal, groups_cal, logits_test, y_test, groups_test, temp: float, alpha: float = 0.10
) -> dict[str, float]:
    """Group-conditional split conformal prediction with ordinal (contiguous-stage) sets."""
    cal = ordinal_scores(logits_cal, temp)[np.arange(len(y_cal)), y_cal]
    by_group = pd.Series(cal).groupby(groups_cal).max().to_numpy()
    rank = math.ceil((len(by_group) + 1) * (1 - alpha))
    cutoff = np.inf if rank > len(by_group) else np.partition(by_group, rank - 1)[rank - 1]
    candidate = ordinal_scores(logits_test, temp) <= cutoff
    covered = candidate[np.arange(len(y_test)), y_test]
    rotten = y_test % 4 == 3
    rotten_fail = pd.Series(~covered[rotten]).groupby(groups_test[rotten]).any()
    misses, trials = int(rotten_fail.sum()), len(rotten_fail)
    upper = (1.0 if misses == trials else beta.ppf(0.95, misses + 1, trials - misses)) if trials else np.nan
    return dict(
        coverage=covered.mean(),
        group_coverage=pd.Series(covered).groupby(groups_test).all().mean(),
        set_size=candidate.sum(1).mean(),
        rotten_miss=(~covered[rotten]).mean() if rotten.any() else np.nan,
        rotten_group_miss_upper95=upper,
    )


def fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    """ROC-AUC via ranks (Mann-Whitney U); NaN if only one class is present."""
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return float((rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cv_threshold_accuracy(y: np.ndarray, p: np.ndarray, ids: np.ndarray) -> float:
    """Accuracy with the threshold (max balanced accuracy) chosen on the other half of the photos (2-fold)."""
    half = ids % 2 == 0
    correct = np.zeros(len(y), bool)
    if any(len(np.unique(y[part])) < 2 for part in (half, ~half)):
        return np.nan
    for fit, use in ((half, ~half), (~half, half)):
        grid = np.unique(p[fit])
        bal = [(np.mean(p[fit][y[fit] == 1] >= t) + np.mean(p[fit][y[fit] == 0] < t)) / 2 for t in grid]
        t = grid[int(np.argmax(bal))]
        correct[use] = (p[use] >= t) == (y[use] == 1)
    return float(correct.mean())


def sultana_probabilities(logits: np.ndarray, views: pd.DataFrame) -> tuple[dict[str, pd.Series], pd.Series]:
    """P(rotten | strawberry) per photo for each view; photos without a detector box fall back to 'center'."""
    frame = views.assign(p=softmax(logits[:, :4], axis=1)[:, 3])
    center = frame[frame.view == "center"].set_index("image_id")
    det = frame[frame.view.str.startswith("det")]
    out = {
        "whole": frame[frame.view == "whole"].set_index("image_id").p.reindex(center.index),
        "center": center.p,
        "det1": det[det.view == "det1"].set_index("image_id").p.reindex(center.index).fillna(center.p),
        "detmean": det.groupby("image_id").p.mean().reindex(center.index).fillna(center.p),
    }
    return out, center.rotten.astype(int)


def sultana_row(logits: np.ndarray, views: pd.DataFrame) -> list[dict]:
    """Binary rotten-vs-fresh metrics per Sultana view."""
    probs, y = sultana_probabilities(logits, views)
    yv = y.to_numpy()
    rows = []
    for view, p in probs.items():
        pv = p.to_numpy()
        rows.append(
            dict(
                view=view,
                auc=fast_auc(yv, pv),
                acc_at_0_5=float(np.mean((pv >= 0.5) == (yv == 1))),
                rotten_called_fresh=float(np.mean(pv[yv == 1] < 0.5)),
                acc_cv_threshold=cv_threshold_accuracy(yv, pv, p.index.to_numpy()),
            )
        )
    return rows
