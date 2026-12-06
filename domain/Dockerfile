FROM python:3.12-slim
WORKDIR /srv
RUN apt-get update && apt-get install -y --no-install-recommends wget && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . /srv/domain
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "domain.main:app", "--host", "0.0.0.0", "--port", "8000"]
