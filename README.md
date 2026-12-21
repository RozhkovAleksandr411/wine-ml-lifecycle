# Wine ML Lifecycle

Индивидуальный проект по дисциплине "Жизненный цикл ML и LLM".

Вариант В - классическая модель машинного обучения.

## Постановка задачи

Цель проекта - разработать сервис классификации вин по результатам
химического анализа и реализовать полный жизненный цикл модели
машинного обучения.

По значениям 13 химических показателей модель определяет предполагаемый
класс сорта винограда, из которого изготовлено вино.

Задача относится к многоклассовой классификации. Целевая переменная
принимает три значения: 1, 2 и 3.

## Пользователь и сценарий использования

Пользователь сервиса - оператор лаборатории.

Оператор передаёт результаты химического анализа образца вина
и получает прогнозируемый класс. При несовпадении прогноза
с заявленным классом оператор дополнительно проверяет образец
и соответствующую лабораторную запись.

Ошибочный прогноз может привести к лишней проверке образца
или пропуску несоответствия. Окончательное решение принимает оператор.

## Архитектура проекта

`prepare → evaluate → validate → publish`

- `prepare` проверяет данные и формирует выборки.
- `evaluate` обучает модели, оценивает качество и сохраняет
  результаты в MLflow.
- `validate` проверяет условия Quality Gate.
- `publish` выбирает лучшую допущенную модель и регистрирует
  её в MLflow Model Registry.

Airflow управляет выполнением pipeline. FastAPI предоставляет
доступ к модели. Docker используется для запуска сервиса
и переключения версий. GitHub Actions запускает тесты и Quality Gate.

## Данные

В проекте используется открытый датасет
[Wine](https://archive.ics.uci.edu/dataset/109/wine)
из репозитория UCI Machine Learning Repository.

- Количество объектов - 178.
- Количество признаков - 13.
- Количество классов - 3.

Данные загружены через `sklearn.datasets.load_wine`.
Нумерация классов приведена к исходным значениям UCI (1, 2, 3).
В названии признака `od280/od315_of_diluted_wines` символ `/`
заменён на `_`.

[Датасет](data/raw/wine.csv) | [Исследовательский анализ](notebooks/01_eda.ipynb)

## Ограничения

- Датасет содержит вина трёх сортов винограда из одного региона Италии.
- Модель рассчитана на классификацию только трёх известных классов.
- Для неизвестного сорта модель также выберет один из известных классов.
- Входные данные должны соответствовать исходным химическим показателям
  и единицам измерения.
- Сервис не предназначен для оценки качества, вкуса, стоимости
  или подтверждения подлинности вина.

## Требования и установка

- Python 3.12
- Git
- Docker Desktop с поддержкой Linux-контейнеров
- GPU не требуется

Команды приведены для Windows PowerShell и выполняются
из корня репозитория после клонирования.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Если Python установлен через uv, вместо первой команды выполнить
`uv venv --python 3.12 .venv`, а после активации окружения -
`python -m ensurepip` перед установкой зависимостей.

Исходные данные и контрольный набор входят в репозиторий.
Дополнительно скачивать датасет и модель не требуется.

## Оценка качества

Данные разделены на обучающую (160 объектов) и контрольную
(18 объектов) выборки с использованием стратификации
и `random_state=42`.

Сравниваются две версии LogisticRegression с одинаковыми
параметрами и стандартизацией признаков (StandardScaler).

- Baseline - 3 признака (flavanoids, color_intensity, proline).
- Candidate - все 13 признаков.

[Контрольный набор v1](eval/wine_v1.jsonl) содержит 16 обычных,
2 пограничных и 2 невалидных случая. Пограничные случаи определены
по минимальному и максимальному значениям alcohol в контрольной выборке.

Основная метрика - Accuracy. Прогноз считается правильным при
совпадении с эталонным классом.

## Quality Gate

Условия допуска модели к выпуску:

- Не менее 15 правильных прогнозов из 18 (83,33%).
- Оба невалидных примера отклонены до вызова модели.
- Версии исходных данных и контрольного набора совпадают.
- Контрольный набор полный, идентификаторы уникальны.

Порог выбран исходя из допустимых трёх ошибок на контрольную
партию из 18 образцов в рамках учебного сценария.

Из допущенных моделей выбирается версия с большей Accuracy
на контрольной выборке. При равенстве сравнивается Accuracy
пятикратной стратифицированной кросс-валидации на обучающей
выборке. При равенстве обеих метрик выбирается первая
переданная модель, поэтому текущая версия указывается первой.
Если ни одна модель не прошла проверку, выпуск блокируется.

## Результаты сравнения моделей

| Модель | Признаки | Accuracy (Test) | Accuracy (CV) |
| --- | --- | --- | --- |
| Baseline | 3 | 94.44% | 94.38% |
| Candidate | 13 | 100% | 98.13% |

Обе модели обучены и сравнены в рамках одного эксперимента MLflow.
Candidate показала лучшие результаты на контрольной выборке
и кросс-валидации.

- [Сравнение моделей](artifacts/reports/model_comparison.png)
- [Запуски в MLflow](artifacts/screenshots/mlflow_runs.png)
- [Сравнение в MLflow](artifacts/screenshots/mlflow_comparison.png)
- [Ноутбук с обучением и разбором ошибок](notebooks/02_model_comparison.ipynb)

При повторном обучении через командную строку метрики
и прогнозы обеих моделей полностью совпали с результатами
в ноутбуке.

- [Воспроизводимость экспериментов](artifacts/screenshots/mlflow_reproducibility.png)

## Демонстрация блокировки выпуска

Для проверки Quality Gate смоделирована ошибка предобработки -
перестановка значений признаков alcohol и malic_acid
после обучения модели.

| Версия | Предобработка | Accuracy | Quality Gate |
| --- | --- | --- | --- |
| Baseline | v1 | 94.44% | PASS |
| Candidate | v1 | 100% | PASS |
| Candidate Bug | v2_bug | 55.56% | FAIL |

Из-за ошибки предобработки Accuracy снизилась со 100% до 55,56%.
Модель правильно классифицировала 10 из 18 образцов.
Quality Gate заблокировал выпуск, так как минимальный порог
составляет 15 из 18 правильных прогнозов (83,33%).

- [Сравнение результатов в MLflow](artifacts/screenshots/mlflow_regression.png)
- [Блокировка выпуска модели](artifacts/screenshots/quality_gate_fail.png)

## Публикация модели

После прохождения Quality Gate для публикации выбрана модель
Candidate с Accuracy 100% на контрольной выборке.

Модель зарегистрирована в MLflow Model Registry под именем
`wine-classifier`. В проведённом эксперименте ей присвоена
версия 2. При повторении проекта номер версии может отличаться.

[Регистрация модели в MLflow](artifacts/screenshots/mlflow_registry.png)

При повторной публикации той же модели используется существующая
версия в Registry.

Для запуска сервиса сохраняются два файла:

- `model.skops` - обученная модель с предобработкой признаков.
- `selection.json` - выбранная версия модели, Run ID и Model URI.

## Запуск pipeline

Подготовка данных, обучение, проверка и публикация модели:

```powershell
$run = "artifacts/runs/run_003"

python -m src.prepare --run-dir $run

python -m src.evaluate --run-dir $run --variant baseline
python -m src.evaluate --run-dir $run --variant candidate

python -m src.validate --run-dir $run --variant baseline
python -m src.validate --run-dir $run --variant candidate

python -m src.publish --run-dir $run --variants baseline candidate
```

Ожидаемый результат: обе модели проходят Quality Gate,
для публикации выбирается Candidate.

Результаты сохраняются в `artifacts/runs/run_003`.
Для нового эксперимента следует использовать другой каталог.

### Проверка блокировки выпуска

```powershell
python -m src.evaluate --run-dir $run --variant candidate_bug
python -m src.validate --run-dir $run --variant candidate_bug
```

Ожидаемый результат: `FAIL` и код завершения 1.

### Просмотр экспериментов в MLflow

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Интерфейс: http://127.0.0.1:5000

Эксперимент `wine` содержит параметры, метрики и артефакты.
Зарегистрированные версии доступны в Model Registry.
Для выполнения pipeline запуск интерфейса не требуется.

## API-сервис

Сервис реализован на FastAPI. Модель загружается при запуске.

- `GET /health` - проверка доступности.
- `GET /version` - версия модели и Run ID.
- `POST /predict` - прогноз класса вина.

Запуск в PowerShell:

```powershell
$env:MODEL_DIR="artifacts/runs/run_003"
python -m uvicorn src.app:app --no-access-log
```

Документация: http://127.0.0.1:8000/docs

Некорректные запросы отклоняются с кодом 422 до вызова модели.

[Примеры логов запросов](artifacts/reports/api_requests.jsonl)

## Тестирование

```powershell
python -m pytest -v
```

Тесты проверяют работу API, обработку ошибок и Quality Gate.

## Непрерывная интеграция (CI)

При отправке изменений в ветку `main` GitHub Actions запускает
автотесты, подготовку данных, обучение и оценку Candidate.
Если Quality Gate не пройден, проверка завершается ошибкой.

[Конфигурация CI](.github/workflows/ci.yml) |
[Результаты проверки](artifacts/screenshots/github_actions.png)

## Оркестрация в Apache Airflow

[DAG wine_pipeline](dags/wine_pipeline.py) выполняет все четыре
этапа pipeline. Если хотя бы одна модель не проходит проверку,
задача публикации блокируется.

Каждый запуск сохраняет результаты в отдельном каталоге
`artifacts/runs/<run_id>` внутри Docker.

### Запуск Airflow

Из корня репозитория в PowerShell:

```powershell
docker build -f Dockerfile.airflow -t wine-airflow:1.0 .

docker run -d `
  --name wine-airflow `
  -p 127.0.0.1:8080:8080 `
  -e AIRFLOW__CORE__LOAD_EXAMPLES=False `
  -v "${PWD}/dags:/opt/airflow/dags:ro" `
  -v "${PWD}/src:/opt/airflow/project/src:ro" `
  -v "${PWD}/data:/opt/airflow/project/data:ro" `
  -v "${PWD}/eval:/opt/airflow/project/eval:ro" `
  -v "${PWD}/.git:/opt/airflow/project/.git:ro" `
  -v wine-airflow-project:/opt/airflow/project `
  wine-airflow:1.0 standalone
```

Настройка прав на запись результатов и чтение версии Git:

```powershell
docker exec -u root wine-airflow chown airflow:root /opt/airflow/project
docker exec wine-airflow git config --global --add safe.directory /opt/airflow/project
```

Интерфейс: http://localhost:8080

Логин `admin`. Получение пароля после запуска:

```powershell
docker exec wine-airflow cat /opt/airflow/simple_auth_manager_passwords.json.generated
```

### Проверка DAG

В интерфейсе Airflow включить `wine_pipeline` и запустить вручную.
Параметр `candidate` определяет модель для сравнения с baseline.

| ID запуска | Параметр | Результат |
|---|---|---|
| wine_run_001 | candidate | Успешная публикация |
| wine_run_002 | candidate_bug | Блокировка публикации |
| wine_run_003 | candidate | Успешный повтор |

Во втором запуске модель получила 10 правильных прогнозов
из 18 при минимальном пороге 15. Задача validate завершилась
ошибкой, publish получила статус upstream_failed.

При повторном запуске метрики и прогнозы совпали с первым
запуском. Предыдущие результаты сохранились.

[Успешный запуск](artifacts/screenshots/airflow_success.png) |
[Блокировка](artifacts/screenshots/airflow_failed.png) |
[История запусков](artifacts/screenshots/airflow_runs.png)

## Docker, выпуск и откат

Для каждой версии сервиса собирается Docker-образ с обученной
моделью и информацией о её происхождении.

### Сборка образов

После выполнения pipeline для `run_003` подготовить Baseline:

```powershell
python -m src.publish --run-dir artifacts/runs/run_003 --variants baseline --output-dir artifacts/runs/release_baseline
```

Собрать образы:

```powershell
docker build --build-arg MODEL_DIR=artifacts/runs/release_baseline -t wine-api:1.0 .
docker build --build-arg MODEL_DIR=artifacts/runs/run_003 -t wine-api:2.0 .
```

### Запуск и переключение версий

Перед запуском освободить порт 8000.

Запуск Baseline:

```powershell
docker run -d --name wine-api -p 127.0.0.1:8000:8000 wine-api:1.0
```

Выпуск Candidate:

```powershell
docker stop wine-api
docker run -d --name wine-api-v2 -p 127.0.0.1:8000:8000 wine-api:2.0
```

Откат на Baseline:

```powershell
docker stop wine-api-v2
docker start wine-api
```

### Smoke-test

После каждого переключения проверить `/health`, `/version`
и `/predict` через [Swagger UI](http://127.0.0.1:8000/docs).

Для проверки использован объект ID 131 с эталонным классом 3.

```json
{
  "alcohol": 12.86,
  "malic_acid": 1.35,
  "ash": 2.32,
  "alcalinity_of_ash": 18.0,
  "magnesium": 122.0,
  "total_phenols": 1.51,
  "flavanoids": 1.25,
  "nonflavanoid_phenols": 0.21,
  "proanthocyanins": 0.94,
  "color_intensity": 4.1,
  "hue": 0.76,
  "od280_od315_of_diluted_wines": 1.29,
  "proline": 630.0
}
```

| Показатель | До выпуска | После выпуска | После отката |
|---|---|---|---|
| Docker-образ | wine-api:1.0 | wine-api:2.0 | wine-api:1.0 |
| Модель | Baseline | Candidate | Baseline |
| Прогноз | 2 | 3 | 2 |
| HTTP-статус | 200 | 200 | 200 |

Candidate правильно классифицировала контрольный объект.
После отката восстановились предыдущая модель и её прогноз.

[Ответ Baseline](artifacts/screenshots/docker_baseline.png) |
[Ответ Candidate](artifacts/screenshots/docker_candidate.png)

## Мониторинг и потребление ресурсов

По [логам API](artifacts/reports/api_requests.jsonl) выполнено 5 запросов.
Три завершились успешно, два получили ожидаемый HTTP 422
из-за некорректных входных данных.

| Показатель | Значение |
|---|---|
| Среднее время обработки запроса | 11,65 мс |
| Время инференса (один прогноз) | 45,02 мс |
| Размер входа | 13 числовых признаков |
| Ошибки HTTP 5xx | 0 |
| CPU контейнера в простое | 0,25% |
| Потребление памяти в простое | 152,7 МиБ |

Модель работает локально, платы за вызов нет.
Отдельные лимиты CPU и памяти контейнера не заданы.
Потребление ресурсов ограничено доступными ресурсами Docker Desktop.

### Проверка показателей

```powershell
$logs = Get-Content artifacts/reports/api_requests.jsonl | ConvertFrom-Json
$logs | Format-Table endpoint, status, duration_ms, inference_ms
$logs | Measure-Object duration_ms -Average
```

Статистика контейнера Candidate (выполнить до отката на Baseline):

```powershell
docker stats --no-stream wine-api-v2
```

Показатели CPU и памяти могут отличаться при повторном измерении.

### Контроль качества после выпуска

Фактический класс вина планируется получать из независимой
экспертной разметки и связывать с прогнозом по `request_id`.

Для последних 18 размеченных запросов используется тот же порог,
что и в Quality Gate. Если правильных прогнозов меньше 15,
проверяем входные данные, логи и версию модели.

При ошибках в данных исправляем их источник. Если подтверждается
ухудшение качества новой модели, выполняем откат на предыдущую
версию Docker-образа и повторяем smoke-test.

### Безопасность

API принимает ровно 13 обязательных числовых признаков.
Пропущенные и лишние поля, строки, NaN и бесконечные значения
отклоняются с HTTP 422.

Персональные данные не используются. Тело запроса не логируется.
В логи записываются идентификатор запроса, метод, маршрут,
HTTP-статус, версия модели, время обработки, прогноз и время
инференса.

Тест `test_extra_field` в [tests/test_api.py](tests/test_api.py)
подтверждает, что запрос с лишним полем отклоняется, модель
не вызывается, а значение поля не попадает в ответ и логи.

## Диагностика

| Проблема | Решение |
|---|---|
| Порт 8000 занят | Остановить предыдущий экземпляр API |
| Не найдены файлы модели | Проверить `MODEL_DIR` и выполнить публикацию |
| HTTP 422 | Проверить названия, количество и типы признаков |
| Quality Gate не пройден | Проверить причины в `validation_<variant>.json` |
| DAG не запускается | Проверить, включён ли DAG в Airflow |

При локальном запуске логи API выводятся в терминал.
Для просмотра логов контейнера Candidate:

```powershell
docker logs wine-api-v2
```