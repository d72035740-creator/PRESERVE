FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY ui ./ui
COPY benchmarks ./benchmarks
COPY scripts ./scripts

RUN pip install --no-cache-dir ".[cv,planning,optimization,ai,mcp,ui]"

ENV PYTHONPATH=/app
EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"

CMD ["python", "-m", "preserve.mcp", "--transport", "streamable-http", "--host", "0.0.0.0", "--port", "8000"]
