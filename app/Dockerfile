FROM python:3.12-slim
WORKDIR /srv
ENV PYTHONPATH=/srv PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends wget build-essential curl && rm -rf /var/lib/apt/lists/*
# torch только CPU: экономит ~2.5 GiB образа и RAM на сервере
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
