"""Three ways to divide the data, and a check that each is what it claims.

random_pair   Pairs shuffled and cut. What the field does by default.
              Test drugs have almost all been seen in training.

cold_single   One drug in each test pair is new, the other is known.
              The realistic case: a new drug meets an existing formulary.

cold_both     Neither drug has been seen. The hardest case, and the one
              that says whether the model learned chemistry or drugs.

A cold split that quietly leaks is worse than no cold split, because it
produces a reassuring number that is wrong. So every split is checked
before it is returned, against what that split promised.
"""

import numpy as np
import pandas as pd


def drugs_in(df):
    return set(df.Drug1_ID) | set(df.Drug2_ID)


def random_pair_split(df, test_size=0.2, seed=0):
    """Shuffle pairs and cut. The optimistic case."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(df))
    cut = int(len(df) * (1 - test_size))
    return df.iloc[order[:cut]].copy(), df.iloc[order[cut:]].copy()


def cold_drug_split(df, test_size=0.2, seed=0, mode="both"):
    """Hold out drugs, not pairs.

    Pairs that straddle the boundary the wrong way are discarded, which is
    why the cold test set is far smaller than a random one. That cost is
    real and gets reported rather than hidden.
    """
    rng = np.random.default_rng(seed)
    all_drugs = sorted(drugs_in(df))
    n_held = max(1, int(len(all_drugs) * test_size))
    held = set(rng.permutation(all_drugs)[:n_held].tolist())

    a_new = df.Drug1_ID.isin(held)
    b_new = df.Drug2_ID.isin(held)

    train = df[~a_new & ~b_new].copy()
    if mode == "both":
        test = df[a_new & b_new].copy()
    elif mode == "single":
        test = df[a_new ^ b_new].copy()
    else:
        raise ValueError("mode must be 'both' or 'single'")
    return train, test


def describe(name, train, test):
    """Report the split, and prove the cold ones are as cold as promised."""
    seen = drugs_in(train)
    a_new = ~test.Drug1_ID.isin(seen)
    b_new = ~test.Drug2_ID.isin(seen)
    both_new = int((a_new & b_new).sum())
    one_new = int((a_new ^ b_new).sum())

    if name.endswith("both") and both_new != len(test):
        raise AssertionError(
            f"{name}: {len(test) - both_new} test pairs are not fully unseen")
    if name.endswith("single") and one_new != len(test):
        raise AssertionError(
            f"{name}: {len(test) - one_new} test pairs do not have exactly "
            "one unseen drug")

    return {
        "split": name,
        "train_pairs": len(train),
        "test_pairs": len(test),
        "train_drugs": len(seen),
        "both_new": both_new,
        "one_new": one_new,
        "train_classes": train.Y.nunique(),
        "test_classes": test.Y.nunique(),
    }


if __name__ == "__main__":
    df = pd.read_csv("data/fixture.csv")
    splits = {
        "random_pair": random_pair_split(df),
        "cold_single": cold_drug_split(df, mode="single"),
        "cold_both": cold_drug_split(df, mode="both"),
    }
    rows = [describe(name, tr, te) for name, (tr, te) in splits.items()]
    print(pd.DataFrame(rows).to_string(index=False))
