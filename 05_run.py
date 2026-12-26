"""Train one model under three splits, and report accuracy AND honesty.

The model is deliberately plain. The variable under test is the split, so
the estimator must not be a confounder: the same model is trained under
every regime and only the data division changes.
"""

import importlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

fixture = importlib.import_module("01_make_fixture")
splits_mod = importlib.import_module("02_splits")
features = importlib.import_module("03_features")
cal = importlib.import_module("04_calibration")


def evaluate(name, train, test, featuriser, model="logreg", seed=0):
    """Fit on train, score on test, measure both correctness and confidence."""
    X_tr, X_te = featuriser.pairs(train), featuriser.pairs(test)
    y_tr, y_te = train.Y.to_numpy(), test.Y.to_numpy()

    if model == "majority":
        clf = DummyClassifier(strategy="most_frequent")
    else:
        clf = LogisticRegression(max_iter=3000, random_state=seed)
    clf.fit(X_tr, y_tr)

    proba = clf.predict_proba(X_te)
    pred = clf.classes_[proba.argmax(axis=1)]

    return {
        "split": name,
        "model": model,
        "n_train": len(train),
        "n_test": len(test),
        "macro_f1": round(f1_score(y_te, pred, average="macro", zero_division=0), 4),
        "micro_f1": round(f1_score(y_te, pred, average="micro", zero_division=0), 4),
        "accuracy": round(accuracy_score(y_te, pred), 4),
        "mean_confidence": round(float(proba.max(axis=1).mean()), 4),
        "ece": round(cal.expected_calibration_error(y_te, proba, clf.classes_), 4),
        "overconfidence": round(cal.overconfidence(y_te, proba, clf.classes_), 4),
        "top_decile_lift": round(cal.top_decile_lift(y_te, proba, clf.classes_), 3),
        "top_decile_accuracy": round(cal.top_decile_accuracy(y_te, proba, clf.classes_), 4),
        "_curve": cal.reliability_curve(y_te, proba, clf.classes_),
    }
def reliability_plot(results, path="results/reliability.png"):
    """Stated confidence against observed accuracy, one line per split."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfectly calibrated")
    for r in results:
        curve = r["_curve"]
        if not curve:
            continue
        ax.plot([p["mean_confidence"] for p in curve],
                [p["accuracy"] for p in curve],
                marker="o", label=f"{r['split']} (ECE {r['ece']:.3f})")
    ax.set_xlabel("confidence the model stated")
    ax.set_ylabel("how often it was actually right")
    ax.set_title("Does the model know when it does not know?")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")


if __name__ == "__main__":
    import os
    os.makedirs("results", exist_ok=True)

    df = pd.read_csv("data/fixture.csv")
    drugs = dict(zip(df.Drug1_ID, df.Drug1))
    drugs.update(zip(df.Drug2_ID, df.Drug2))
    f = features.Featuriser(n_bits=512).fit(drugs)

    import sys
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    regimes = {
        "random_pair": splits_mod.random_pair_split(df, seed=seed),
        "cold_single": splits_mod.cold_drug_split(df, seed=seed, mode="single"),
        "cold_both": splits_mod.cold_drug_split(df, seed=seed, mode="both"),
    }

    results = []
    for name, (train, test) in regimes.items():
        splits_mod.describe(name, train, test)
        for model in ("majority", "logreg"):
            r = evaluate(name, train, test, f, model=model)
            results.append(r)
            print(f"  {name:12s} {model:9s} macro-F1 {r['macro_f1']:.3f}  "
                  f"acc {r['accuracy']:.3f}  conf {r['mean_confidence']:.3f}  "
                  f"ECE {r['ece']:.3f}")

    table = pd.DataFrame([{k: v for k, v in r.items() if k != "_curve"}
                          for r in results])
    table.to_csv(f"results/results_seed{seed}.csv", index=False)
    print()
    print(table.to_string(index=False))

    reliability_plot([r for r in results if r["model"] == "logreg"], f"results/reliability_seed{seed}.png")
