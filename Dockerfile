FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN python -m pip install --upgrade pip && python -m pip install .

COPY configs ./configs
COPY scripts ./scripts
COPY examples ./examples

ENTRYPOINT ["qflab"]
CMD ["demo", "--config", "configs/demo.yaml"]
