FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch \
 && pip install --no-cache-dir -r requirements.txt

COPY mangapointnet/ ./mangapointnet/
COPY models/ ./models/
COPY server.py cli.py ./

ENV PORT=8000 \
    DEFAULT_MODE=high-recall \
    ORT_THREADS=4 \
    MAX_CONCURRENCY=2 \
    MAX_IMAGE_MB=30

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
