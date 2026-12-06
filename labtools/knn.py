"""Метод ближайших соседей с евклидовым расстоянием."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


class _NearestNeighbors(BaseEstimator):
    def __init__(self, n_neighbors=5, weights="uniform"):
        self.n_neighbors = n_neighbors
        self.weights = weights

    def _fit_data(self, X, y, *, numeric_target=False):
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=numeric_target)
        if not isinstance(self.n_neighbors, Integral) or not 1 <= self.n_neighbors <= len(X):
            raise ValueError("n_neighbors должно быть целым числом от 1 до размера выборки")
        if self.weights not in ("uniform", "distance"):
            raise ValueError("weights должно быть 'uniform' или 'distance'")
        self._X = X.copy()
        return y

    def _neighbors(self, X):
        check_is_fitted(self, "_X")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        for sample in X:
            distances = np.linalg.norm(self._X - sample, axis=1)
            # При равенстве расстояний сохраняем порядок обучающих образцов.
            nearest = np.argsort(distances, kind="stable")[: self.n_neighbors]
            local = distances[nearest]
            if self.weights == "uniform":
                weights = np.ones_like(local)
            elif local[0] == 0:
                weights = (local == 0).astype(float)
            else:
                # Общий множитель сокращается при голосовании и усреднении.
                weights = local[0] / local
            yield nearest, weights


class KNNClassifier(ClassifierMixin, _NearestNeighbors):
    """Выбирает класс с наибольшей суммой весов соседей."""

    def fit(self, X, y):
        y = self._fit_data(X, y)
        check_classification_targets(y)
        self.classes_, self._labels = np.unique(y, return_inverse=True)
        return self

    def predict(self, X):
        predictions = []
        for nearest, weights in self._neighbors(X):
            votes = np.bincount(self._labels[nearest], weights, minlength=len(self.classes_))
            predictions.append(self.classes_[np.argmax(votes)])
        return np.asarray(predictions, dtype=self.classes_.dtype)


class KNNRegressor(RegressorMixin, _NearestNeighbors):
    """Предсказывает взвешенную среднюю целевую величину соседей."""

    def fit(self, X, y):
        self._targets = self._fit_data(X, y, numeric_target=True).copy()
        return self

    def predict(self, X):
        return np.array([
            np.average(self._targets[nearest], weights=weights)
            for nearest, weights in self._neighbors(X)
        ])
