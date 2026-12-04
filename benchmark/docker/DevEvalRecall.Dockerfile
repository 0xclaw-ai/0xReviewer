FROM python:3.9-slim

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirement.txt /tmp/deveval-requirement.txt

RUN python -m pip install --upgrade "pip==23.3" \
    && python -m pip install -r /tmp/deveval-requirement.txt \
    && python -m pip install "func-timeout==4.3.5" "tqdm==4.65.0"

WORKDIR /deveval/parser

ENTRYPOINT ["python", "recall_k.py"]
