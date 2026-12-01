import numpy as np
import pytest
from scipy.special import softmax
from sklearn.metrics import f1_score, roc_auc_score

from freshdistill.metrics import (
    conformal,
    cv_threshold_accuracy,
    fast_auc,
    fit_temperature,
    macro_f1,
    metrics,
    ordinal_scores,
)


def test_macro_f1_matches_sklearn():
    rng = np.random.default_rng(0)
    y, pred = rng.integers(0, 8, 500), rng.integers(0, 8, 500)
    pred[:200] = y[:200]
    expected = f1_score(y, pred, labels=range(8), average="macro", zero_division=0)
    assert macro_f1(y, pred) == pytest.approx(expected)


def test_macro_f1_counts_absent_classes_as_zero():
    y = np.array([0, 0, 1, 1])
    assert macro_f1(y, y) == pytest.approx(2 / 8)


def test_fast_auc_matches_sklearn_and_handles_one_class():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    p = rng.random(300) + 0.3 * y
    assert fast_auc(y, p) == pytest.approx(roc_auc_score(y, p))
    assert np.isnan(fast_auc(np.ones(5, int), rng.random(5)))


def test_fit_temperature_recovers_scaling():
    rng = np.random.default_rng(2)
    z = rng.normal(size=(4000, 8)) * 2
    y = np.array([rng.choice(8, p=row) for row in softmax(z, axis=1)])
    assert fit_temperature(3 * z, y) == pytest.approx(3, rel=0.1)


def test_metrics_perfect_predictions():
    y = np.repeat(np.arange(8), 5)
    logits = np.eye(8)[y] * 20
    m = metrics(logits, y)
    assert m["acc8"] == 1 and m["f1_8"] == pytest.approx(1)
    assert m["rotten_recall"] == 1 and m["rotten_as_fresh"] == 0 and m["stage_mae"] == 0


def test_ordinal_scores_grow_from_the_mode_within_the_predicted_fruit():
    logits = np.log(np.array([[0.05, 0.6, 0.25, 0.05, 0.01, 0.01, 0.02, 0.01]]))
    scores = ordinal_scores(logits, 1.0)[0]
    assert scores[1] == 0  # the mode costs nothing
    assert scores[2] < scores[0] < scores[3]  # neighbours join in order of mass, the set stays contiguous
    assert np.isinf(scores[4:]).all()  # the other fruit is never in the set


def test_conformal_reaches_target_coverage():
    rng = np.random.default_rng(3)
    n = 3000
    y = rng.integers(0, 8, n)
    logits = rng.normal(size=(n, 8))
    logits[np.arange(n), y] += 1.5
    logits[np.arange(n), (y // 4) * 4] += 0.5
    half = n // 2
    groups = np.arange(n)
    out = conformal(logits[:half], y[:half], groups[:half], logits[half:], y[half:], groups[half:], temp=1.0, alpha=0.1)
    assert out["coverage"] >= 0.87
    assert 1 <= out["set_size"] <= 8


def test_cv_threshold_accuracy_separable():
    y = np.array([0, 1] * 20)
    p = y + np.linspace(0, 0.1, 40)
    photo_ids = np.arange(40) // 2  # both halves (even / odd ids) hold both classes
    # The threshold sits on a fitted score, so a positive just below it in the other half can miss.
    assert cv_threshold_accuracy(y, p, photo_ids) >= 0.95
    assert np.isnan(cv_threshold_accuracy(y, p, np.arange(40)))  # a half with one class cannot fit a threshold
