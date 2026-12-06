"""Случайный лес на деревьях CART из лабораторной работы 3."""

import numpy as np

from .tree import TreeClassifier, TreeRegressor


class _Forest:
    tree_type = None

    def __init__(
        self, n_estimators=36, *, max_features="sqrt", max_depth=None,
        min_samples_leaf=1, random_state=42,
    ):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) == 0:
            raise ValueError("Ожидаются матрица признаков и вектор целей одинаковой длины.")
        if X.shape[1] == 0 or not np.isfinite(X).all():
            raise ValueError("Входная матрица должна содержать конечные числовые признаки.")
        if not isinstance(self.n_estimators, (int, np.integer)) or self.n_estimators < 1:
            raise ValueError("Число деревьев должно быть положительным целым.")

        rng = np.random.default_rng(self.random_state)
        trees = []
        for _ in range(self.n_estimators):
            # Выборка с возвращением имеет ту же длину, что и исходная.
            rows = rng.integers(len(y), size=len(y))
            tree = self.tree_type(
                max_features=self.max_features,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                random_state=int(rng.integers(2**31)),
            )
            trees.append(tree.fit(X[rows], y[rows]))

        self.estimators_ = trees
        self.n_features_in_ = X.shape[1]
        return self

    def _prediction_array(self, X):
        if not hasattr(self, "estimators_"):
            raise ValueError("Сначала обучите лес методом fit.")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Число признаков должно совпадать с обучающей выборкой.")
        if not np.isfinite(X).all():
            raise ValueError("Признаки должны быть конечными числами.")
        return X


class ForestClassifier(_Forest):
    """Усреднение распределений классов в листьях деревьев."""

    tree_type = TreeClassifier

    def fit(self, X, y):
        super().fit(X, y)
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        X = self._prediction_array(X)
        probabilities = np.zeros((len(X), len(self.classes_)))
        for tree in self.estimators_:
            # В bootstrap-выборке могут отсутствовать редкие классы.
            columns = np.searchsorted(self.classes_, tree.classes_)
            probabilities[:, columns] += tree.predict_proba(X)
        return probabilities / len(self.estimators_)

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]


class ForestRegressor(_Forest):
    """Среднее арифметическое предсказаний деревьев регрессии."""

    tree_type = TreeRegressor

    def predict(self, X):
        X = self._prediction_array(X)
        prediction = np.zeros(len(X))
        for tree in self.estimators_:
            prediction += tree.predict(X)
        return prediction / len(self.estimators_)
