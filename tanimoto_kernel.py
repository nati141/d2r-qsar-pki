import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class CountTanimotoKernelTransformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        pass

    @staticmethod
    def _count_tanimoto(x, y):
        x = np.asarray(x, dtype=np.int64)
        y = np.asarray(y, dtype=np.int64)

        m = np.minimum(x, y).sum()
        denom = x.sum() + y.sum() - m

        if denom == 0:
            return 1.0
        return float(m / denom)

    def fit(self, X, y=None):
        self.X_train_ = np.asarray(X, dtype=np.int64)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.int64)
        X_train = self.X_train_

        m = X.shape[0]
        n = X_train.shape[0]
        K = np.empty((m, n), dtype=np.float64)

        for i in range(m):
            for j in range(n):
                K[i, j] = self._count_tanimoto(X[i], X_train[j])

        return K