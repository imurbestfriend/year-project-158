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

## Предсказания Gemma

`POST /forward` принимает вопрос и два разных варианта ответа. Gemma 3 1B IT
выбирает между ними в заданном порядке без вмешательств. Запросы не сохраняются в базе.
Модель работает в отдельном процессе на той же машине. Без него маршрут возвращает
`503`, остальные разделы сервиса доступны.

### Запуск модели

Для Linux или WSL нужны Python 3.12, uv, make, flock и доступ к
[весам Gemma](https://huggingface.co/google/gemma-3-1b-it).
При первом запуске из корня репозитория выполняются вход в Hugging Face и загрузка весов.
Если нужная ревизия уже в кеше, эти команды можно пропустить.

```bash
uvx --from huggingface-hub hf auth login
uvx --from huggingface-hub hf download google/gemma-3-1b-it \
  --revision dcc83ea841ab6100d6b47a070329e1ba4cf78752
```

Команда `make inference` из корня запускает один процесс в текущем терминале.
Модель загружается один раз в FP32. При наличии CUDA используется GPU, иначе CPU.
После появления сообщения `Uvicorn running` локальный API автоматически получает
доступ к модели через Unix-сокет. Для остановки служит Ctrl+C.

При запуске API через Docker Engine в той же системе подключение сокета выполняется
из `apps/api` во втором терминале. Файл `.env` описан в [инструкции по запуску](../../README.md#запуск-сервиса).

```bash
docker compose -f docker-compose.yml -f compose.inference.yml up --build -d --wait --force-recreate api web
```

После перезапуска процесса модели сокет создаётся заново, поэтому для Docker
команда повторяется. При одновременном использовании локального MLflow в команду
перед `up` добавляется `-f compose.mlflow.yml` после [настройки MLflow](#локальный-mlflow-в-wsl).

### Пример запроса

```bash
curl -fsS http://127.0.0.1:8000/forward -H 'Content-Type: application/json' \
  -d '{"question":"What is 2 + 2?","answer_a":"4","answer_b":"5"}'
```

Поле `choice` содержит `A`, `B` или `tie` при равных логитах. Поля `p_a` и `p_b`
дают вероятности следующего токена по всему словарю. Их сумма может быть меньше единицы.
Поля `p_a_given_ab` и `p_b_given_ab` показывают вероятности при выборе только из A и B.
Для проверки влияния порядка нужен второй запрос с переставленными ответами.

Ограничения составляют 4096 символов для вопроса, 512 для каждого варианта и 1024 токена
для всего запроса с шаблоном. При превышении лимитов, одинаковых ответах или служебных
токенах возвращается `422`. Одновременно выполняется один запрос. Пока модель занята,
новый запрос получает `503`. Время ожидания ответа модели ограничено 60 секундами.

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
