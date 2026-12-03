# Pinned by digest: python:3.13.1-slim-bookworm (multi-arch index: amd64 + arm64)
FROM python:3.13.1-slim-bookworm@sha256:031ebf3cde9f3719d2db385233bcb18df5162038e9cda20e64e08f49f4b47a2f

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Dependencies first (layer cache), hash-verified, no resolver surprises.
COPY requirements.lock .
RUN pip install --no-deps --require-hashes -r requirements.lock

COPY src ./src
COPY tests ./tests
COPY data ./data
COPY scripts ./scripts
COPY pyproject.toml README.md ./

RUN useradd --create-home --uid 10001 engine && mkdir -p /app/out && chown -R engine /app
USER engine

ENTRYPOINT ["python", "-m", "bondengine"]
CMD ["run"]
