"""Reusable scaler wrappers for CatBoost, SVR, Kernel Ridge, and KNN."""
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from knn_capacity import feature_array


class ScaledEstimator:
    def __init__(self, est, scaler_name='standard'):
        self.est = est
        self.scaler_name = scaler_name

    def _make_scaler(self):
        return {'standard': StandardScaler, 'robust': RobustScaler, 'minmax': MinMaxScaler}[self.scaler_name]()

    def fit(self, X, y):
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        self.sx = self._make_scaler().fit(X)
        self.sy = StandardScaler().fit(y)
        self.est.fit(self.sx.transform(X), self.sy.transform(y).ravel())
        return self

    def predict(self, X):
        p = np.asarray(self.est.predict(self.sx.transform(X)), dtype=float).reshape(-1, 1)
        return self.sy.inverse_transform(p).ravel()


class AnchoredKNN:
    def __init__(self, params):
        self.params = params

    def _design(self, x):
        z = self.scaler_.transform(feature_array(x)[:, self.params['cols']])
        z[:, 0] *= self.params['first_feature_weight']
        return z

    def fit(self, x, y):
        from sklearn.neighbors import KNeighborsRegressor
        p = self.params
        cls = {'standard': StandardScaler, 'robust': RobustScaler, 'minmax': MinMaxScaler}[p['scaler']]
        self.scaler_ = cls().fit(feature_array(x)[:, p['cols']])
        self.model_ = KNeighborsRegressor(
            n_neighbors=p['k'], p=p['p'], weights=p['weights'], algorithm='brute', n_jobs=1,
        ).fit(self._design(x), y)
        return self

    def predict(self, x):
        return self.model_.predict(self._design(x))
