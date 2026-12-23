# API экспериментов

[Запуск через Docker Compose](../../README.md#запуск-сервиса) · [Swagger](http://127.0.0.1:8000/docs) · [Интерфейс](../web/README.md)

FastAPI читает результаты из PostgreSQL. При первом запуске Alembic создаёт таблицы
и загружает [16 тестовых запусков](../../research/experiments/results/cp3-624673ca8ba44888.json).
Метрики в API записаны в долях. Значение `0.58` соответствует 58%.

## Примеры запросов

Примеры проверки подключения к базе, выборки двух запусков SAE и сравнения методов по доле согласия.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS 'http://127.0.0.1:8000/experiments?method=sae&limit=2'
curl -fsS http://127.0.0.1:8000/models/compare
```

`GET /models/compare` усредняет результаты по методу и версии данных.
По умолчанию он учитывает исходные запуски. Для пользовательских записей используется `?source=user`.

Для сравнения нужны от двух до шести ID одной серии, версии данных и выборки.

```bash
curl -fsS http://127.0.0.1:8000/lab/compare -H 'Content-Type: application/json' \
  -d '{"ids":["a097c6d86c1d437d","6770b2ed2ffb4e75"]}'
```

## Как добавить результат

Регистрация доступна в Swagger через `POST /auth/register`. Для входа нужны логин
и пароль в **Authorize**. JWT действует 30 минут.

Пример тела запроса `POST /experiments` для публикации результата.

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

Для импорта нужен [MLflow](../tracking/README.md) с журналом экспериментов.
После входа в Swagger маршрут `GET /lab/me` возвращает ID текущей учётной записи.
Этот ID задаёт администратора импорта в `apps/api/.env`.

| Переменная | Значение |
|---|---|
| `LAB_ADMIN_ID` | Проверенный ID администратора. Пустое поле отключает импорт. После пересоздания базы нужна повторная проверка ID |
| `LAB_TRACKING_URL` | Адрес MLflow, доступный из API. Для двух локальных процессов подойдёт `http://127.0.0.1:5050`. В контейнере этот адрес ведёт в сам контейнер |
| `LAB_PUBLIC_URL` | Ссылка для браузера без учётных данных и параметров запроса. Можно оставить пустой |
| `LAB_EXPERIMENT` | Имя эксперимента в MLflow. По умолчанию `SAE Steering` |

После изменения настроек API требуется перезапуск. Для доступного по сети трекера
достаточно `docker compose up -d --wait` в `apps/api`. Для локального MLflow в WSL
подходит [подключение через сокет](#локальный-mlflow-в-wsl).

Импорт запускается через `POST /lab/sync` в Swagger. Результат доступен всем пользователям.
Повторный импорт обновляет записи по `journal_id`. В `GET /lab/summary` учитываются завершённые
запуски с данными о серии, выборке и метриках. При удалении запуска в MLflow его копия
остаётся в базе API. Для истории метрик и списка артефактов нужен работающий трекер.

### Локальный MLflow в WSL

Если Docker Engine и MLflow работают в одной Ubuntu с systemd, контейнер может обращаться
к трекеру через Unix-сокет. MLflow остаётся на `127.0.0.1:5050`. Команды выполняются
из `apps/api` после настройки `LAB_ADMIN_ID`. Для доступа к сокету нужен закрытый каталог
в файловой системе Linux. Только команды Docker могут требовать `sudo`.

```bash
install -d -m 700 .mlflow
systemd-run --user --unit=cp4-mlflow --collect \
  --socket-property="ListenStream=$PWD/.mlflow/tracking.sock" \
  --socket-property=RemoveOnStop=yes --socket-property=SocketMode=0666 \
  /usr/lib/systemd/systemd-socket-proxyd 127.0.0.1:5050
docker compose -f docker-compose.yml -f compose.mlflow.yml up -d --wait --force-recreate api web
```

В контейнер передаётся только сокет. Доступ к нему даёт доступ к API трекера.
После перезапуска WSL подключение создаётся заново. Для возврата к обычному режиму
с сохранением импортированных данных достаточно двух команд.

```bash
docker compose up -d --wait
systemctl --user stop cp4-mlflow.socket cp4-mlflow.service
```

## Запуск без Docker

Для локальной проверки подойдёт SQLite. В каталоге `apps/api` нужен файл `.env`
по [образцу](.env.example). Команда `openssl rand -hex 32` генерирует значение `JWT_SECRET`.

```bash
uv sync --locked
export DATABASE_URL=sqlite:///./local.db
uv run alembic upgrade head
uv run uvicorn app.main:app --reload
```

Проверки API запускаются из корня командой `make check-api`.

## Podman на macOS

Понадобятся `podman`, `podman-compose` и файл `.env` из [инструкции](../../README.md#запуск-сервиса).
Команда `podman machine init` создаёт виртуальную машину при первой настройке,
`podman machine start` запускает её. Из `apps/api` сервис запускается командой
`podman-compose up --build -d` и останавливается через `podman-compose down`.
