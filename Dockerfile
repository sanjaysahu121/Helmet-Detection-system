FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

# OpenCV & image/system libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Project files & runtime directories
COPY app/ ./app/
COPY src/ ./src/
COPY model/ ./model/
COPY alert.wav ./alert.wav
COPY make_alert.py ./make_alert.py

RUN mkdir -p /app/app/results /app/app/uploads /app/video_feed

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.app:app --host 0.0.0.0 --port ${PORT:-8000}"]