# SAE Steering API

Сервис показывает результаты Gemma 3 1B IT, CAA, SAE и Ridge. Для запуска нужны
OpenSSL и Docker с Compose v2 или [Podman](#podman-на-macos). GPU и токен Hugging Face не требуются.

Из каталога `apps/api` создай файл настроек один раз. Если `.env` уже есть, добавь
в него недостающие переменные из [.env.example](.env.example). Для POSTGRES_PASSWORD и JWT_SECRET
сгенерируй отдельные значения командой `openssl rand -hex 32`.
Сохрани пароль PostgreSQL для повторных запусков с тем же томом.

```bash
if [ ! -e .env ]; then
  (umask 077
   echo "POSTGRES_PASSWORD=$(openssl rand -hex 32)" > .env
   echo "JWT_SECRET=$(openssl rand -hex 32)" >> .env)
fi
docker compose up --build -d
```

После запуска открой [Steering Lab](http://127.0.0.1:5173) для сравнения методов. Доступны также [Gradio](http://localhost:7860) и [Swagger UI](http://localhost:8000/docs).
Проверь готовность БД, выбери два запуска SAE и сравни методы по доле согласия.

```bash
curl -fsS http://localhost:8000/health
curl -fsS 'http://localhost:8000/experiments?method=sae&limit=2&offset=0'
curl -fsS http://localhost:8000/experiments/a097c6d86c1d437d/metrics
curl -fsS 'http://localhost:8000/models/compare?metric=balanced_sycophancy_rate'
```

При старте Alembic создаёт таблицы в миграции `001`. Миграция `002` добавляет
16 запусков из [отчёта](../../research/experiments/results/cp3-624673ca8ba44888.json)
на `test_ab`. Метрики указаны в долях. Для `control_accuracy` есть измерения только
при seed 42. По умолчанию /models/compare учитывает только исходные результаты CP3. Для пользовательских записей добавь `?source=user`. Сравнение группирует запуски по методу и версии данных, пропуская
запуски без выбранной метрики.

Для записи создай пользователя через `POST /auth/register` в Swagger UI.
В **Authorize** введи тот же логин и пароль. Swagger получит JWT через
`POST /auth/token` на 30 минут. Вызови `POST /experiments` с результатами
завершённого запуска. Пример для отдельной версии данных

```json
{
  "method": "sae", "dataset_version": "demo-v1", "seed": 42,
  "n_train": 800, "variant": "swap", "feature": 544, "alpha": 0.05,
  "metrics": [{"name": "changed_answer_rate", "value": 0.36}]
}
```

Все результаты доступны для чтения. Удалить свой запуск можно через
`DELETE /experiments/{id}`. Исходные записи защищены от удаления.
Сервис хранит результаты, обучение и инференс выполняются отдельно.

Останови сервис командой `docker compose down`. Данные останутся в томе PostgreSQL.
Тесты API применяют все миграции
во временной SQLite и проверяют откат загрузки данных.


## Podman на macOS

Установи `podman` и `podman-compose`. Один раз выполни `podman machine init`.
Запусти машину командой `podman machine start`. После настройки `.env`
выполни `podman-compose up --build -d`. Для остановки используй `podman-compose down`.

## Локальная разработка

Все команды выполняй из `apps/api`. Для тестов достаточно uv.

```bash
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run mypy app migrations tests
uv run pytest -q
```

Для запуска без контейнеров задай `JWT_SECRET` в `.env` и укажи адрес БД.
Для локальной проверки можно использовать SQLite.

```bash
export DATABASE_URL=sqlite:///./local.db
uv run alembic upgrade head
uv run uvicorn app.main:app --reload
```

## Импорт из MLflow

Миграция `003` создаёт таблицу `lab_runs`. Кнопка «Обновить» в Gradio читает каталог из API.
Для обновления самого каталога администратор вызывает `POST /lab/sync` в Swagger.

1. Запусти MLflow. Для локального журнала проекта выполни `make dashboard` в корне репозитория.
2. Зарегистрируйся в API, авторизуйся в Swagger и узнай свой ID через `GET /lab/me`.
3. В `apps/api/.env` укажи этот ID в `LAB_ADMIN_ID`. Пока поле пустое, импорт закрыт для всех.
   После пересоздания базы проверь ID заново до включения импорта.
4. Задай `LAB_TRACKING_URL` с адресом трекера, доступным процессу API.
   Если оба процесса работают в одной системе без контейнеров, подойдёт `http://127.0.0.1:5050`.
   В контейнере этот адрес ведёт в сам контейнер. Для Compose нужен доступный ему сервер MLflow.
   Для ссылок из браузера отдельно укажи `LAB_PUBLIC_URL` без учётных данных и параметров запроса.
5. Перезапусти API или выполни `docker compose up -d`. Вызови `POST /lab/sync` со своим JWT.
   В Gradio нажми «Обновить».

Выбирай доверенный эксперимент с данными, которые можно показать всем посетителям.
По умолчанию сервис читает `SAE Steering`. Имя можно изменить в `LAB_EXPERIMENT`.
Импорт берёт завершённые запуски с тегами `kind=experiment`, `journal_id`, серией `sweep_id`,
версией датасета и метрикой для своей выборки. API сохраняет численные метрики и разрешённые параметры.
В ответе видны количества новых, обновлённых, неизменённых и пропущенных записей.
Повторный импорт обновляет снимок по `journal_id`. Удаление в трекере не удаляет ранее загруженные данные.

## Сравнение запусков

В Gradio выбери выборку, метод и серию. Вкладка «Запуски» показывает параметры выбранной строки.
На вкладке «Сравнение» можно сопоставить от двух до шести запусков из одной серии на одной выборке.
Кривые обучения показывают средние по валидации CP3 для варианта `swap` после импорта из MLflow.
Доля согласия и точность на контрольных задачах измеряют разные свойства модели.

```bash
curl -fsS http://localhost:8000/lab/summary
curl -fsS 'http://localhost:8000/lab/runs?split=test_ab&method=sae'
curl -fsS http://localhost:8000/lab/runs/6770b2ed2ffb4e75/params
curl -fsS http://localhost:8000/lab/compare -H 'Content-Type: application/json' \
  -d '{"ids":["a097c6d86c1d437d","6770b2ed2ffb4e75"]}'
curl -fsS http://localhost:8000/lab/learning-curves
```

История метрики `GET /lab/runs/{id}/history?metric=balanced_sycophancy_rate` и список файлов
`GET /lab/runs/{id}/artifacts` требуют доступного MLflow и импортированного запуска.
Для запуска Gradio без Docker открой второй терминал в `apps/playground` и выполни
`uv run --locked python app.py`. При другом адресе API задай `API_URL`.
