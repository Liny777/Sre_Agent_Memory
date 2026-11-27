ARG PYTHON_IMAGE=python:3.12-slim-bookworm
FROM ${PYTHON_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MEMORY_DATA_DIR=/data

WORKDIR /app
COPY requirements.txt ./
RUN python -m pip --disable-pip-version-check install --no-cache-dir -r requirements.txt \
    && python -m pip check \
    && groupadd --system --gid 10001 memory \
    && useradd --system --uid 10001 --gid 10001 --create-home memory \
    && install -d -m 0700 -o 10001 -g 10001 /data

COPY reme_local/*.py ./reme_local/

USER 10001:10001
EXPOSE 8765
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
    CMD ["python", "-c", "from urllib.request import build_opener, ProxyHandler; build_opener(ProxyHandler({})).open('http://127.0.0.1:8765/healthz', timeout=2).close()"]

CMD ["python", "-m", "uvicorn", "reme_local.service:create_app", "--factory", "--host", "0.0.0.0", "--port", "8765", "--workers", "1"]
