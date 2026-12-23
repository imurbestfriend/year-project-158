# API экспериментов

[Запуск через Docker Compose](../../README.md#запуск-сервиса) · [Swagger](http://127.0.0.1:8000/docs) · [Интерфейс](../web/README.md)

FastAPI читает результаты из PostgreSQL. При первом запуске Alembic создаёт таблицы
и загружает [16 тестовых запусков](../../research/experiments/results/cp3-624673ca8ba44888.json).
Метрики в API записаны в долях. Значение `0.58` соответствует 58%.

## Примеры запросов

Проверь подключение к базе, запроси два запуска SAE и сравни методы по доле согласия.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS 'http://127.0.0.1:8000/experiments?method=sae&limit=2'
curl -fsS http://127.0.0.1:8000/models/compare
```

`GET /models/compare` усредняет результаты по методу и версии данных.
По умолчанию он учитывает исходные запуски. Для пользовательских записей добавь `?source=user`.

Для сравнения отдельных запусков укажи от двух до шести ID одной серии, версии данных и выборки.

```bash
curl -fsS http://127.0.0.1:8000/lab/compare -H 'Content-Type: application/json' \
  -d '{"ids":["a097c6d86c1d437d","6770b2ed2ffb4e75"]}'
```

## Как добавить результат

1. Создай учётную запись через `POST /auth/register` в Swagger.
2. В **Authorize** введи логин и пароль. JWT действует 30 минут.
3. Отправь результат завершённого эксперимента через `POST /experiments`.

```json
{
  "method": "sae", "dataset_version": "demo-v1", "seed": 42,
  "n_train": 800, "variant": "swap", "feature": 544, "alpha": 0.05,
  "metrics": [{"name": "changed_answer_rate", "value": 0.36}]
}
```

Публикацию увидят все пользователи в `GET /experiments`. Удалить её может автор
через `DELETE /experiments/{id}`. В каталог `/lab/runs` попадают только исходные данные и импорт из MLflow.

## Импорт из MLflow

1. Запусти [MLflow](../tracking/README.md) на компьютере с журналом экспериментов.
2. Авторизуйся в Swagger и проверь ID своей учётной записи через `GET /lab/me`.
3. Заполни настройки импорта в `apps/api/.env` по таблице ниже.
4. Перезапусти API. Для Compose выполни `docker compose up -d` из `apps/api`.
5. Вызови `POST /lab/sync` в Swagger и проверь количество запусков через `GET /lab/summary`.

| Переменная | Значение |
|---|---|
| `LAB_ADMIN_ID` | Проверенный ID администратора. Пустое поле отключает импорт. После пересоздания базы проверь ID заново |
| `LAB_TRACKING_URL` | Адрес MLflow, доступный из API. Для двух локальных процессов подойдёт `http://127.0.0.1:5050`. В контейнере этот адрес ведёт в сам контейнер |
| `LAB_PUBLIC_URL` | Ссылка для браузера без учётных данных и параметров запроса. Можно оставить пустой |
| `LAB_EXPERIMENT` | Имя эксперимента в MLflow. По умолчанию `SAE Steering` |

Импортируй только данные, которые можно открыть всем пользователям. Повторный импорт
обновляет записи по `journal_id`. При удалении запуска в MLflow его копия остаётся в базе API.
Для истории метрик и списка артефактов нужен доступ к работающему трекеру.

## Запуск без Docker

В каталоге `apps/api` создай `.env` по [образцу](.env.example). Для `JWT_SECRET` сгенерируй
значение командой `openssl rand -hex 32`. Для локальной проверки подойдёт SQLite.

```bash
uv sync --locked
export DATABASE_URL=sqlite:///./local.db
uv run alembic upgrade head
uv run uvicorn app.main:app --reload
```

Проверки API запускаются из корня командой `make check-api`.

## Podman на macOS

Установи `podman` и `podman-compose`. Один раз выполни `podman machine init`,
затем `podman machine start`. Подготовь `.env` по [инструкции](../../README.md#запуск-сервиса).
Из `apps/api` выполни `podman-compose up --build -d`. Для остановки используй `podman-compose down`.
