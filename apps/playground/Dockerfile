FROM docker.io/library/python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.12.15 /uv /usr/local/bin/uv
ENV PATH="/app/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 GRADIO_SERVER_NAME=0.0.0.0
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-cache && useradd --create-home playground
COPY app.py views.py ./
USER playground
EXPOSE 7860
CMD ["python", "app.py"]
