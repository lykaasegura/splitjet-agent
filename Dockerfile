# Governing: GOV-0003
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN groupadd --system nonroot \
    && useradd --system --gid nonroot --create-home nonroot \
    && chown nonroot:nonroot /app

COPY requirements.txt /app/requirements.txt

RUN pip install --no-cache-dir --require-hashes -r /app/requirements.txt

COPY --chown=nonroot:nonroot pyproject.toml README.md /app/
COPY --chown=nonroot:nonroot tripsplit_agent /app/tripsplit_agent
COPY --chown=nonroot:nonroot evals /app/evals

USER nonroot

EXPOSE 8080

CMD ["adk", "api_server", "--host", "0.0.0.0", "--port", "8080", "."]
