import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedGroupKFold


def stratified_group_split_cv(X, y, groups, n_splits=5, n_bins=10, shuffle=True, random_state=141):
    # duplicates="drop" handles repeated values that can break qcut
    y_binned = pd.qcut(y, q=n_bins, labels=False, duplicates="drop")

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
    return sgkf.split(X, y_binned, groups)


def stratified_group_train_test_split(X, y, groups, n_splits=5, n_bins=10, shuffle=True, random_state=141):
    idx_train, idx_test = next(stratified_group_split_cv(
        X, y, groups,
        n_splits=n_splits,
        n_bins=n_bins, 
        shuffle=shuffle, 
        random_state=random_state))

    return (
        X.iloc[idx_train], y.iloc[idx_train],
        X.iloc[idx_test],  y.iloc[idx_test]
    )


class MorganFPTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, radius=3, n_bits=2048):
        self.radius = radius
        self.n_bits = n_bits

    def fit(self, X, y=None):
        return self 

    def transform(self, X, smiles_col="Smiles_parent",):
        fpgen = AllChem.GetMorganGenerator(radius=self.radius, fpSize=self.n_bits)
        mols = [Chem.MolFromSmiles(smile) for smile in X[smiles_col]]

        morgan_fps = pd.DataFrame(np.array([fpgen.GetCountFingerprintAsNumPy(mol) for mol in mols]), index=X.index)

        return morgan_fps
