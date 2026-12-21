# SAE Steering API

Сервис показывает результаты Gemma 3 1B IT, CAA, SAE и Ridge. Для запуска нужны
OpenSSL и Docker с Compose v2 или [Podman](#podman-на-macos). GPU и токен Hugging Face не требуются.

Из каталога `apps/api` создай файл настроек один раз. Если `.env` уже есть, добавь
в него недостающие переменные из [.env.example](.env.example). Для каждой
сгенерируй отдельное значение командой `openssl rand -hex 32`.
Сохрани пароль PostgreSQL для повторных запусков с тем же томом.

```bash
if [ ! -e .env ]; then
  (umask 077
   echo "POSTGRES_PASSWORD=$(openssl rand -hex 32)" > .env
   echo "JWT_SECRET=$(openssl rand -hex 32)" >> .env)
fi
docker compose up --build -d
```

После запуска открой [Swagger UI](http://localhost:8000/docs).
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
при seed 42. Сравнение группирует запуски по методу и версии данных, пропуская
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
Тесты API применяют обе миграции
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
