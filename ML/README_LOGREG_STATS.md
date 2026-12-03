# Логистическая регрессия на данных датасета ЭКГ-записей

Модель: 180 признаков (15 признаков × 12 отведений), StandardScaler,
OneVsRestClassifier(LogisticRegression(C=1, class_weight=None, solver="lbfgs",
max_iter=3000)). Порог присвоения метки суперкласса — 0.5. Порядок: NORM, MI, STTC, CD, HYP.
Scaler обучен только на тренировочной выборке.

Признаки каждого отведения: среднее, медиана, RMS, минимум, максимум,
стандартное отклонение, IQR, медианное абсолютное отклонение от
медианы, квантили 5% и 95%, асимметрия, эксцесс, средний модуль скорости,
RMS скорости и максимальный модуль скорости.

## Запуск из корня проекта

```bash
uv sync --all-groups
uv run python ML/train_logreg_stats.py
uv run python ML/predict_logreg_stats.py 1 (в качестве аргумента указано ecg_id=1)
```

Содержимое records100 должно находиться в ML/records с исходными подпапками
и файлами .hea/.dat. Требуются 100 Гц, 1000 отсчётов, 12 отведений, mV.
Скрипт прекращает работу при некорректной записи.
CSV берутся из ML/databases через datavase_shortcuts.read_database.

## Результаты

- models/logreg_stats_v1.joblib: словарь с pipeline (scaler + classifier),
  порядком признаков и меток, порогом и параметрами входа;
- results/logreg_stats_v1/metadata.json: параметры, версии библиотек;
- results/logreg_stats_v1/validation_metrics.json и validation_per_class.csv:
  общие метрики модели и отдельные метрики по супеклассам.