FROM docker.io/library/python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.12.15 /uv /usr/local/bin/uv
ENV PATH="/app/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY pyproject.toml uv.lock ./
ARG UV_EXTRA
RUN uv sync --locked --no-dev --no-cache ${UV_EXTRA:+--extra "$UV_EXTRA"} && useradd --create-home api
COPY alembic.ini ./
COPY app/ app/
COPY migrations/ migrations/
USER api
EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]
