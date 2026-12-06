"""CART для числовых признаков: бинарные разбиения по порогу."""

from numbers import Integral

import numpy as np


def _best_split(X, values, features, min_leaf):
    """Возвращает признак и порог с максимальным уменьшением неоднородности."""
    n = len(X)
    columns = X[:, features]
    order = np.argsort(columns, axis=0, kind="stable")
    sorted_x = np.take_along_axis(columns, order, axis=0)
    sizes = np.arange(1, n)
    valid_sizes = (sizes >= min_leaf) & (n - sizes >= min_leaf)
    valid = (sorted_x[:-1] < sorted_x[1:]) & valid_sizes[:, None]
    if not valid.any():
        return None

    # Для класса values содержит индикаторы, для регрессии — числовую цель.
    # Выигрыш SSE = n / (n_L * n_R) * ||sum_L - n_L * mean||².
    # Сумма SSE по индикаторам классов равна n * Gini.
    left_sum = np.cumsum(values[order], axis=0)[:-1]
    deviation = left_sum - sizes[:, None, None] * values.mean(axis=0)
    gain = np.einsum("ijk,ijk->ij", deviation, deviation)
    gain *= (n / (sizes * (n - sizes)))[:, None]
    gain[~valid] = -np.inf
    feature_index, row = np.unravel_index(gain.T.argmax(), gain.T.shape)
    lower = sorted_x[row, feature_index]
    upper = sorted_x[row + 1, feature_index]
    midpoint = lower / 2 + upper / 2
    threshold = midpoint if lower <= midpoint < upper else lower
    return features[feature_index], threshold


class _Tree:
    def __init__(self, max_depth=None, min_samples_leaf=1, max_features=None, random_state=42):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def _feature_count(self, n_features):
        if self.max_features is None:
            return n_features
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if isinstance(self.max_features, Integral) and 1 <= self.max_features <= n_features:
            return int(self.max_features)
        raise ValueError("max_features must be None, 'sqrt' or an integer from 1 to n_features")

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if (X.ndim != 2 or not all(X.shape) or y.shape != (len(X),)
                or not np.isfinite(X).all()):
            raise ValueError("Expected finite 2D X and a 1D target of the same length")
        if not isinstance(self.min_samples_leaf, Integral) or self.min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be a positive integer")
        if self.max_depth is not None and (
                not isinstance(self.max_depth, Integral) or self.max_depth < 0):
            raise ValueError("max_depth must be a nonnegative integer or None")

        self.n_features_in_ = X.shape[1]
        count = self._feature_count(self.n_features_in_)
        all_features = np.arange(self.n_features_in_)
        rng = np.random.default_rng(self.random_state)
        nodes = []
        predictions = []

        def grow(x_node, y_node, depth):
            node_id = len(nodes)
            nodes.append((-1, 0.0, -1, -1))
            predictions.append(y_node.mean(axis=0))
            if (depth == self.max_depth or len(x_node) < 2 * self.min_samples_leaf
                    or np.all(y_node == y_node[0])):
                return node_id

            features = all_features if count == len(all_features) else rng.permutation(all_features)
            split = _best_split(x_node, y_node, features[:count], self.min_samples_leaf)
            # Если выбранные признаки константны или не позволяют создать два
            # листа нужного размера, пробуем оставшиеся признаки по одному.
            for feature in features[count:]:
                if split is not None:
                    break
                split = _best_split(x_node, y_node, [feature], self.min_samples_leaf)
            if split is None:
                return node_id

            feature, threshold = split
            left = x_node[:, feature] <= threshold
            left_id = grow(x_node[left], y_node[left], depth + 1)
            right_id = grow(x_node[~left], y_node[~left], depth + 1)
            nodes[node_id] = (feature, threshold, left_id, right_id)
            return node_id

        grow(X, self._encode_target(y), 0)
        features, thresholds, left_children, right_children = zip(*nodes)
        self.features_ = np.asarray(features, dtype=int)
        self.thresholds_ = np.asarray(thresholds)
        self.left_children_ = np.asarray(left_children, dtype=int)
        self.right_children_ = np.asarray(right_children, dtype=int)
        self.values_ = np.stack(predictions)
        return self

    def apply(self, X):
        """Находит для каждой строки индекс листа в массивах дерева."""
        X = np.asarray(X, dtype=float)
        if not hasattr(self, "features_"):
            raise ValueError("Call fit before apply")
        if X.ndim != 2 or X.shape[1] != self.n_features_in_ or not np.isfinite(X).all():
            raise ValueError("Expected finite 2D X with the same features as training")
        node_ids = np.zeros(len(X), dtype=int)
        rows = np.arange(len(X))
        while len(rows):
            current = node_ids[rows]
            internal = self.features_[current] >= 0
            rows, current = rows[internal], current[internal]
            go_left = X[rows, self.features_[current]] <= self.thresholds_[current]
            node_ids[rows] = np.where(go_left, self.left_children_[current], self.right_children_[current])
        return node_ids


class TreeClassifier(_Tree):
    """Дерево с критерием Джини и голосованием по доле класса в листе."""

    def _encode_target(self, y):
        self.classes_, labels = np.unique(y, return_inverse=True)
        return np.eye(len(self.classes_))[labels]

    def predict_proba(self, X):
        return self.values_[self.apply(X)]

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class TreeRegressor(_Tree):
    """Дерево для квадратичной ошибки, прогноз в листе равен среднему."""

    def _encode_target(self, y):
        values = np.asarray(y, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Regression target must be finite")
        return values[:, None]

    def predict(self, X):
        return self.values_[self.apply(X), 0]
