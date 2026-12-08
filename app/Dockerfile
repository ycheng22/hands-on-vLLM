# Extraction service image (vLLM itself runs natively in WSL2 with GPU access).
FROM python:3.12-slim
WORKDIR /srv
RUN pip install --no-cache-dir "fastapi>=0.115" "uvicorn>=0.34" "pydantic>=2.10" \
    "httpx>=0.27" "prometheus-client>=0.20" "pyyaml>=6.0" \
 && useradd --create-home --uid 10001 app
COPY app/ app/
COPY data/__init__.py data/schema.py data/prompts.py data/
USER app
EXPOSE 8080
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
