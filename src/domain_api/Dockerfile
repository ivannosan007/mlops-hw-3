FROM python:3.11-slim

WORKDIR /app
COPY src/domain_api/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY src/domain_api /app/src/domain_api
COPY data /app/data

ENV PYTHONPATH=/app
CMD ["uvicorn", "src.domain_api.app:app", "--host", "0.0.0.0", "--port", "8001"]
