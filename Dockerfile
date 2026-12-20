FROM python:3.11-slim

RUN apt-get update -qq && apt-get install -y -qq ffmpeg wget libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY scripts/download_assets.sh ./scripts/
RUN chmod +x ./scripts/download_assets.sh && ./scripts/download_assets.sh

COPY . .

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
