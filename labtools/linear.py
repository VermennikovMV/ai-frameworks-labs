"""Линейная регрессия методом наименьших квадратов и многоклассовая логистическая регрессия."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data


class LeastSquaresRegressor(RegressorMixin, BaseEstimator):
    """Минимизирует сумму квадратов ошибок с L2-штрафом alpha * ||w||²."""

    def __init__(self, alpha=0.0):
        self.alpha = alpha

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=float, y_numeric=True)
        if self.alpha < 0:
            raise ValueError("alpha must be non-negative")
        x_mean, y_mean = X.mean(axis=0), y.mean()
        design, target = X - x_mean, y - y_mean
        if self.alpha > 0:
            # Дополнительные строки задают штраф только на коэффициенты признаков.
            n_features = design.shape[1]
            design = np.vstack((design, np.sqrt(self.alpha) * np.eye(n_features)))
            target = np.concatenate((target, np.zeros(n_features)))
        self.coef_ = np.linalg.lstsq(design, target, rcond=None)[0]
        self.intercept_ = y_mean - x_mean @ self.coef_
        return self

    def predict(self, X):
        check_is_fitted(self, "coef_")
        X = validate_data(self, X, reset=False, dtype=float)
        return X @ self.coef_ + self.intercept_


class SoftmaxClassifier(ClassifierMixin, BaseEstimator):
    """Мультиномиальная логистическая регрессия с аналитическим градиентом."""

    def __init__(self, C=1.0, max_iter=1600, tol=1e-8):
        self.C = C
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=float)
        if self.C <= 0:
            raise ValueError("C must be positive")
        self.classes_, labels = np.unique(y, return_inverse=True)
        n_classes = len(self.classes_)
        if n_classes < 2:
            raise ValueError("At least two classes are required")
        n_samples, n_features = X.shape
        design = np.column_stack((X, np.ones(n_samples)))
        positions = np.arange(n_samples)

        def loss_and_gradient(parameters):
            weights = parameters.reshape(n_features + 1, n_classes)
            scores = design @ weights
            log_probs = scores - logsumexp(scores, axis=1, keepdims=True)
            penalty = np.sum(weights[:-1] ** 2) / (2 * self.C)
            loss = (-log_probs[positions, labels].sum() + penalty) / n_samples
            residuals = np.exp(log_probs)
            residuals[positions, labels] -= 1
            gradient = design.T @ residuals
            gradient[:-1] += weights[:-1] / self.C
            return loss, gradient.ravel() / n_samples

        solution = minimize(
            loss_and_gradient,
            np.zeros((n_features + 1) * n_classes),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter, "gtol": self.tol, "ftol": 1e-13},
        )
        if not solution.success:
            raise RuntimeError(f"Softmax optimization failed: {solution.message}")
        weights = solution.x.reshape(n_features + 1, n_classes)
        self.coef_ = weights[:-1].T
        self.intercept_ = weights[-1]
        self.n_iter_ = solution.nit
        return self

    def decision_function(self, X):
        check_is_fitted(self, "coef_")
        X = validate_data(self, X, reset=False, dtype=float)
        return X @ self.coef_.T + self.intercept_

    def predict_proba(self, X):
        scores = self.decision_function(X)
        return np.exp(scores - logsumexp(scores, axis=1, keepdims=True))

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]
