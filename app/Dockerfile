FROM python:3.12-slim
WORKDIR /srv
ENV PYTHONPATH=/srv PIP_NO_CACHE_DIR=1 HF_HOME=/srv/hf_cache
RUN apt-get update && apt-get install -y --no-install-recommends wget build-essential curl && rm -rf /var/lib/apt/lists/*
# torch только CPU: экономит ~2.5 GiB образа и RAM на сервере
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt
# эмбеддер запекается в образ (HF_HOME=/srv/hf_cache): рантайм не зависит от сети,
# а именованный том hf_cache при первом запуске инициализируется этими файлами
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('intfloat/multilingual-e5-small', device='cpu'); print('e5 baked')" \
 || (sleep 20 && python -c "from sentence_transformers import SentenceTransformer as S; S('intfloat/multilingual-e5-small', device='cpu'); print('e5 baked (retry)')")
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
