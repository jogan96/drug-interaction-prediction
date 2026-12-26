"""Featurise drugs, then build a representation for a pair of them.

Memory matters. There are 20,000 pairs but only 598 drugs, so fingerprints
are computed once per drug and pairs are assembled by lookup. Fingerprints
are also sparse, roughly 2% of bits set, so they are stored sparse.
"""

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem import rdFingerprintGenerator as rfg
from scipy import sparse

RDLogger.DisableLog("rdApp.*")

DESCRIPTORS = {
    "mw": Descriptors.MolWt,
    "logp": Descriptors.MolLogP,
    "tpsa": Descriptors.TPSA,
    "hbd": Descriptors.NumHDonors,
    "hba": Descriptors.NumHAcceptors,
    "rotb": Descriptors.NumRotatableBonds,
    "rings": Descriptors.RingCount,
    "aromatic_rings": Descriptors.NumAromaticRings,
    "heavy_atoms": Descriptors.HeavyAtomCount,
    "fraction_csp3": Descriptors.FractionCSP3,
}


class Featuriser:
    def __init__(self, n_bits=1024, radius=2, scale=True):
        self.n_bits = n_bits
        self.scale = scale
        self._gen = rfg.GetMorganGenerator(radius=radius, fpSize=n_bits)

    def fit(self, smiles):
        """Featurise every drug once."""
        ids, fps, descs = [], [], []
        for drug_id, smi in smiles.items():
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            fps.append(self._gen.GetFingerprintAsNumPy(mol).astype(np.uint8))
            descs.append([fn(mol) for fn in DESCRIPTORS.values()])
            ids.append(drug_id)

        self.ids = ids
        self.index = {d: i for i, d in enumerate(ids)}
        self.fps = sparse.csr_matrix(np.vstack(fps))

        raw = np.asarray(descs, dtype=np.float64)
        if self.scale:
            std = raw.std(axis=0)
            std[std == 0] = 1.0
            raw = (raw - raw.mean(axis=0)) / std
        self.descs = raw.astype(np.float32)
        return self

    def pairs(self, df):
        """Build the model input for every row of a dataframe.

        A drug pair has no natural order, so the representation is made
        symmetric: the union and intersection of the two fingerprints, and
        the sum and absolute difference of the descriptors. Concatenation
        would make (A,B) and (B,A) different inputs and let the model learn
        an ordering that does not exist in the chemistry.
        """
        left = df.Drug1_ID.map(self.index).to_numpy()
        right = df.Drug2_ID.map(self.index).to_numpy()

        fa, fb = self.fps[left], self.fps[right]
        both = fa.maximum(fb)
        shared = fa.multiply(fb)

        da, db = self.descs[left], self.descs[right]
        numeric = np.hstack([da + db, np.abs(da - db)])

        return sparse.hstack(
            [both, shared, sparse.csr_matrix(numeric)], format="csr"
        ).astype(np.float32)


if __name__ == "__main__":
    import pandas as pd
    from importlib import import_module

    drugs = import_module("01_make_fixture").build_drugs()
    f = Featuriser(n_bits=512).fit(drugs)
    df = pd.read_csv("data/fixture.csv")
    X = f.pairs(df)
    print(f"{len(f.ids)} drugs featurised, {len(DESCRIPTORS)} descriptors")
    print(f"pair matrix: {X.shape}, {X.nnz:,} non-zero")

    a, b = f.ids[3], f.ids[40]
    one = f.pairs(pd.DataFrame({"Drug1_ID": [a], "Drug2_ID": [b]}))
    two = f.pairs(pd.DataFrame({"Drug1_ID": [b], "Drug2_ID": [a]}))
    print("order-independent:", (one != two).nnz == 0)
