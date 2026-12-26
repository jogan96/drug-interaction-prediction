"""Build a fake DDI dataset where I control the answer.

Two kinds of signal are planted on purpose:

  propensity  each drug gets a random interaction tendency with no
              structural basis. Only learnable by having seen that drug.

  structural  a rule derived from the molecule itself, so it should
              survive to drugs the model has never encountered.

A random split can exploit both. A cold split can only exploit the
second. If the pipeline does not show that, the pipeline is broken.
"""

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

SCAFFOLDS = ["c1ccccc1", "C1CCNCC1", "c1ccncc1", "C1CCOC1",
             "c1ccc2ccccc2c1", "C1CCCCC1", "c1cnc2ccccc2n1",
             "C1CCN(CC1)C", "c1ccsc1", "c1cc[nH]c1"]
SUBS = ["", "C", "CC", "CCC", "O", "N", "Cl", "F",
        "C(=O)O", "C(=O)N", "S(=O)(=O)N", "OC", "CN", "C#N"]
TAILS = ["", "C", "CO", "CN", "CCl"]

N_CLASSES = 20
N_PAIRS = 20000
IDENTITY_SHARE = 0.60


def build_drugs():
    """Combine the fragments into molecules, keeping only ones RDKit parses."""
    smiles = {}
    for scaffold in SCAFFOLDS:
        for sub in SUBS:
            for tail in TAILS:
                candidate = sub + scaffold + tail
                if Chem.MolFromSmiles(candidate) is not None:
                    smiles[f"DB{len(smiles):05d}"] = candidate
    return smiles


def plant_signal(smiles, seed=0):
    """Give each drug one learnable property and one unlearnable one."""
    rng = np.random.default_rng(seed)
    bucket, propensity = {}, {}
    for drug_id, smi in smiles.items():
        logp = Descriptors.MolLogP(Chem.MolFromSmiles(smi))
        bucket[drug_id] = int(np.clip((logp + 2) / 1.5, 0, 4))
        propensity[drug_id] = int(rng.integers(0, N_CLASSES))
    return bucket, propensity


def make_pairs(smiles, bucket, propensity, seed=0):
    """Sample unique drug pairs and label them from the planted signals."""
    rng = np.random.default_rng(seed + 1)
    ids = sorted(smiles)
    rows, seen = [], set()
    while len(rows) < N_PAIRS:
        i, j = rng.integers(0, len(ids), 2)
        if i == j:
            continue
        a, b = ids[i], ids[j]
        key = frozenset((a, b))
        if key in seen:
            continue
        seen.add(key)
        if rng.random() < IDENTITY_SHARE:
            label = propensity[a] if rng.random() < 0.5 else propensity[b]
        else:
            label = (bucket[a] * 4 + bucket[b]) % N_CLASSES
        rows.append((a, smiles[a], b, smiles[b], int(label)))
    return pd.DataFrame(
        rows, columns=["Drug1_ID", "Drug1", "Drug2_ID", "Drug2", "Y"])


if __name__ == "__main__":
    drugs = build_drugs()
    bucket, propensity = plant_signal(drugs)
    pairs = make_pairs(drugs, bucket, propensity)
    pairs.to_csv("data/fixture.csv", index=False)
    print(f"{len(drugs)} drugs, {len(pairs)} pairs, {pairs.Y.nunique()} classes")
    print(f"pairs per drug: {2 * len(pairs) / len(drugs):.0f}")
    print(f"largest class: {pairs.Y.value_counts(normalize=True).iloc[0]:.1%}")
    print("wrote data/fixture.csv")
