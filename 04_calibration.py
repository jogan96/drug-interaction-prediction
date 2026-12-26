"""Is the model's confidence honest?

Accuracy asks whether predictions are right. Calibration asks whether the
confidence attached to them means anything. A model that says 90% and is
right 90% of the time is calibrated. One that says 90% and is right 60% of
the time is overconfident, and dangerous in a clinical alerting system
because the threshold you set for showing a warning no longer holds.

A 2026 systematic review found only 4 of 60 graph-based DDI studies
reported calibration at all.
"""

import numpy as np


def confidence_and_correctness(y_true, proba, classes):
    """The model's top probability, and whether that top guess was right."""
    best = proba.argmax(axis=1)
    return proba.max(axis=1), (classes[best] == y_true)


def expected_calibration_error(y_true, proba, classes, n_bins=10):
    """Average gap between stated confidence and observed accuracy.

    Predictions are binned by confidence. In each bin we compare how often
    the model was right with how confident it claimed to be, and average
    those gaps weighted by how many predictions fall in each bin.
    0 is perfect. Higher is worse.
    """
    conf, correct = confidence_and_correctness(y_true, proba, classes)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        if in_bin.sum() == 0:
            continue
        ece += in_bin.mean() * abs(correct[in_bin].mean() - conf[in_bin].mean())
    return float(ece)


def reliability_curve(y_true, proba, classes, n_bins=10):
    """Points for a reliability diagram: stated confidence vs real accuracy."""
    conf, correct = confidence_and_correctness(y_true, proba, classes)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        if in_bin.sum() == 0:
            continue
        rows.append({
            "bin_mid": (lo + hi) / 2,
            "mean_confidence": float(conf[in_bin].mean()),
            "accuracy": float(correct[in_bin].mean()),
            "count": int(in_bin.sum()),
        })
    return rows


def overconfidence(y_true, proba, classes):
    """Mean confidence minus mean accuracy. Positive means overconfident."""
    conf, correct = confidence_and_correctness(y_true, proba, classes)
    return float(conf.mean() - correct.mean())


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    classes = np.array([0, 1])
    y = rng.integers(0, 2, 4000)

    honest = np.zeros((4000, 2))
    honest[np.arange(4000), y] = 0.7
    honest[np.arange(4000), 1 - y] = 0.3
    flip = rng.random(4000) > 0.7
    y_obs = np.where(flip, 1 - y, y)

    print("A model that says 0.70 and is right about 70% of the time")
    print(f"  ECE            {expected_calibration_error(y_obs, honest, classes):.3f}")
    print(f"  overconfidence {overconfidence(y_obs, honest, classes):+.3f}")

    cocky = np.zeros((4000, 2))
    cocky[np.arange(4000), y] = 0.99
    cocky[np.arange(4000), 1 - y] = 0.01
    print("The same predictions, but claiming 0.99")
    print(f"  ECE            {expected_calibration_error(y_obs, cocky, classes):.3f}")
    print(f"  overconfidence {overconfidence(y_obs, cocky, classes):+.3f}")


def top_decile_lift(y_true, proba, classes):
    """Accuracy among the most confident 10% of predictions, over baseline.

    This is the question a clinical alerting system actually asks: if I only
    show warnings the model is most sure about, are those warnings better?
    A lift near 1.0 means confidence is useless as a filter.
    """
    conf, correct = confidence_and_correctness(y_true, proba, classes)
    cut = np.quantile(conf, 0.9)
    top = conf >= cut
    if top.sum() == 0 or correct.mean() == 0:
        return float("nan")
    return float(correct[top].mean() / correct.mean())


def top_decile_accuracy(y_true, proba, classes):
    """Accuracy among the most confident 10%, in absolute terms.

    The ratio version flatters a cold split, because a large multiple of a
    very low base is still very low. Compare this against the majority-class
    baseline for the same split, not against the split's own mean.
    """
    conf, correct = confidence_and_correctness(y_true, proba, classes)
    top = conf >= np.quantile(conf, 0.9)
    return float(correct[top].mean()) if top.sum() else float("nan")
