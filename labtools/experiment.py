"""Одинаковые правила подбора и оценки для всех лабораторных работ."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline

from .data import ROOT, load_tasks

__all__ = ["load_tasks", "select_model", "evaluate", "save_results"]
VARIANTS = ("sklearn_base", "sklearn_tuned", "custom_base", "custom_tuned")
TASK_METRICS = {"classification": ("macro_f1", "accuracy"), "regression": ("mae", "rmse")}


def _macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


def _write_csv(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as pending:
        temp = Path(pending.name)
    try:
        table.to_csv(temp, index=False, lineterminator="\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _parameters(estimator):
    # Имена функций однозначно задают преобразование и не зависят от адреса в памяти.
    return {key: value.__name__ if callable(value) else value
            for key, value in estimator.get_params(deep=False).items()}


def _model_configuration(model):
    steps = model.steps if isinstance(model, Pipeline) else [("model", model)]
    preprocessing = [{"type": type(step).__name__, "parameters": _parameters(step)}
                     for _, step in steps[:-1]]
    estimator = steps[-1][1]
    return {
        "estimator": type(estimator).__name__,
        "parameters": json.dumps(_parameters(estimator), ensure_ascii=False, sort_keys=True),
        "preprocessing": json.dumps(preprocessing, ensure_ascii=False, sort_keys=True),
    }


def select_model(task, candidates, *, lab=None, baseline=None):
    """Сравнить модели на обучающих блоках. Если задана работа, записать полный подбор."""
    if lab is not None and baseline not in candidates:
        raise ValueError("Для отчёта CV укажите базовую конфигурацию из списка кандидатов.")
    criterion = _macro_f1 if task.name == "classification" else mean_absolute_error
    rows = []
    configurations = []
    for name, make_estimator in candidates.items():
        scores = []
        for fit, valid in task.cv:
            model = make_estimator()
            if lab is not None and not scores:
                configurations.append(_model_configuration(model))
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
    winner = table.loc[best, "candidate"]
    if lab is not None:
        report = table[["candidate"]].assign(
            task=task.name,
            metric=TASK_METRICS[task.name][0],
            baseline=table["candidate"].eq(baseline),
            selected=table["candidate"].eq(winner),
        )
        report = pd.concat([report, pd.DataFrame(configurations), table.drop(columns="candidate")], axis=1)
        _write_csv(report, ROOT / "results" / "cv" / f"{lab}_{task.name}.csv")
    return winner, table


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
    _write_csv(table, ROOT / "results" / f"{lab}.csv")
    return table
