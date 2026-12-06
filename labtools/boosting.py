"""Gradient boosting with the CART regressor from laboratory work 3."""

import numpy as np

from labtools.tree import TreeRegressor


class _Boosting:
    def __init__(self, n_estimators=25, learning_rate=0.1, max_depth=1,
                 min_samples_leaf=2, random_state=42):
        if not isinstance(n_estimators, (int, np.integer)) or n_estimators < 1:
            raise ValueError("n_estimators must be a positive integer")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

    def _tree(self, rng):
        return TreeRegressor(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=int(rng.integers(2**31 - 1)),
        )


class BoostingRegressor(_Boosting):
    """Fit successive shallow trees to residuals under squared error."""

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        if y.ndim != 1 or len(y) != len(X) or not len(y) or not np.isfinite(y).all():
            raise ValueError("Expected one finite target per sample")
        self.initial_ = y.mean()
        prediction = np.full(y.shape, self.initial_)
        self.trees_ = []
        rng = np.random.default_rng(self.random_state)
        for _ in range(self.n_estimators):
            tree = self._tree(rng).fit(X, y - prediction)
            prediction += self.learning_rate * tree.predict(X)
            self.trees_.append(tree)
        return self

    def predict(self, X):
        prediction = np.full(len(X), self.initial_)
        for tree in self.trees_:
            prediction += self.learning_rate * tree.predict(X)
        return prediction


def _softmax(scores):
    exponentials = np.exp(scores - scores.max(axis=1, keepdims=True))
    return exponentials / exponentials.sum(axis=1, keepdims=True)


class BoostingClassifier(_Boosting):
    """Multinomial log-loss with a diagonal Newton update in each leaf."""

    def fit(self, X, y):
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X) or not len(y):
            raise ValueError("Expected one class label per sample")
        self.classes_, labels, counts = np.unique(y, return_inverse=True, return_counts=True)
        n_classes = len(self.classes_)
        if n_classes < 2:
            raise ValueError("At least two classes are required")
        self.initial_ = np.log(counts / len(y))
        scores = np.tile(self.initial_, (len(y), 1))
        self.stages_ = []
        rng = np.random.default_rng(self.random_state)

        for _ in range(self.n_estimators):
            # All class gradients in this stage use the same starting scores.
            probabilities = _softmax(scores)
            stage = []
            for k in range(n_classes):
                p = probabilities[:, k]
                residual = (labels == k) - p
                tree = self._tree(rng).fit(X, residual)
                leaves = tree.apply(X)
                numerator = np.bincount(leaves, weights=residual)
                curvature = np.bincount(leaves, weights=p * (1 - p))
                values = np.divide(numerator, curvature, out=np.zeros_like(numerator),
                                   where=curvature > np.finfo(float).eps)
                values *= (n_classes - 1) / n_classes
                scores[:, k] += self.learning_rate * values[leaves]
                stage.append((tree, values))
            self.stages_.append(stage)
        return self

    def predict_proba(self, X):
        scores = np.tile(self.initial_, (len(X), 1))
        for stage in self.stages_:
            for k, (tree, values) in enumerate(stage):
                scores[:, k] += self.learning_rate * values[tree.apply(X)]
        return _softmax(scores)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
