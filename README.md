# ИИ-фреймворки. Лабораторные работы

Классификация гласных по акустическим признакам (Vowel Recognition) и прогноз массы тела по измерениям (Body Dimensions). Для обеих задач сравниваются модели scikit-learn и собственные реализации до и после настройки.

1. [Метод ближайших соседей](notebooks/01_knn.ipynb)
2. [Логистическая и линейная регрессия](notebooks/02_linear.ipynb)
3. [Решающее дерево](notebooks/03_tree.ipynb)
4. [Случайный лес](notebooks/04_forest.ipynb)
5. [Градиентный бустинг](notebooks/05_boosting.ipynb)

[Итоговое сравнение](notebooks/06_comparison.ipynb) · [Все тестовые оценки](results/all_experiments.csv) · [Эффект настройки](results/model_selection.csv)

[Кросс-валидация по блокам](results/cv) · [Ошибки KNN на тесте](results/diagnostics)

## Запуск

Команды для Python 3.13 выполняются из корня репозитория.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab
```

Данные скачиваются при первом запуске. Для полного пересчёта выполните ноутбуки с 01 по 06.
