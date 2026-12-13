# One container, two processes: the FastAPI service on an internal port and
# the Streamlit demo on the public $PORT. See start-cloud.sh.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Render sets $PORT; 8501 keeps `docker run -p 8501:8501` working locally.
ENV PORT=8501
EXPOSE 8501

CMD ["bash", "start-cloud.sh"]
