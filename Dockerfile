FROM  python:3.12.9-slim

COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /uvx /bin/

WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY README.md ./
RUN uv sync --frozen --no-install-project --no-dev --group app

COPY app ./app
COPY src ./src

RUN uv sync --frozen --no-dev --group app

ENV PATH="/app/.venv/bin:$PATH"

RUN useradd --create-home --uid 1000 appuser \
    && chown -R appuser:appuser /app
USER appuser

WORKDIR /app/app

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]