"""Одинаковые правила подбора и оценки для всех лабораторных работ."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, root_mean_squared_error

from .data import ROOT, load_tasks

__all__ = ["load_tasks", "select_model", "evaluate", "save_results"]
VARIANTS = ("sklearn_base", "sklearn_tuned", "custom_base", "custom_tuned")
TASK_METRICS = {"classification": ("macro_f1", "accuracy"), "regression": ("mae", "rmse")}


def _macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


def select_model(task, candidates):
    """Сравнить настройки на обучающих блоках. При равенстве выбрать первую."""
    criterion = _macro_f1 if task.name == "classification" else mean_absolute_error
    rows = []
    for name, make_estimator in candidates.items():
        scores = []
        for fit, valid in task.cv:
            model = make_estimator()
            model.fit(task.X_train[fit], task.y_train[fit])
            pred = model.predict(task.X_train[valid])
            scores.append(criterion(task.y_train[valid], pred))
        rows.append({
            "candidate": name,
            "mean": np.mean(scores),
            "std": np.std(scores),
            **{f"fold_{k}": score for k, score in enumerate(scores, start=1)},
        })
    table = pd.DataFrame(rows)
    best = table["mean"].idxmax() if task.name == "classification" else table["mean"].idxmin()
    return table.loc[best, "candidate"], table


def evaluate(task, estimator):
    """Обучить на полной обучающей выборке и оценить на фиксированном тесте."""
    estimator.fit(task.X_train, task.y_train)
    pred = estimator.predict(task.X_test)
    if task.name == "classification":
        return {"macro_f1": _macro_f1(task.y_test, pred), "accuracy": accuracy_score(task.y_test, pred)}
    return {"mae": mean_absolute_error(task.y_test, pred), "rmse": root_mean_squared_error(task.y_test, pred)}


def save_results(lab, rows):
    """Сохранить измерения по обеим задачам, сохраняя полную точность."""
    table = pd.DataFrame(rows)
    expected = {(task, variant) for task in TASK_METRICS for variant in VARIANTS}
    if len(table) != len(expected) or set(zip(table["task"], table["variant"])) != expected:
        raise ValueError("Ожидаются четыре варианта для каждой из двух задач.")
    for task, metrics in TASK_METRICS.items():
        values = table.loc[table["task"] == task, list(metrics)].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"В таблице для {task} есть пропущенные или бесконечные оценки.")
    table = table[["task", "variant", "macro_f1", "accuracy", "mae", "rmse"]]
    directory = ROOT / "results"
    directory.mkdir(exist_ok=True)
    table.to_csv(directory / f"{lab}.csv", index=False, lineterminator="\n")
    return table
