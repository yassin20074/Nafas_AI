# Nafas AI — Multimodal Respiratory Screening & Triage Backend

Production-ready FastAPI microservice powering **Nafas AI**, integrating chest X-ray classification (DenseNet-121 + Grad-CAM++), camera-based vital signs estimation (MediaPipe + Sliding-Window POS rPPG), acoustic cough analysis (AST Gatekeeper + Noise Reduction), a LangGraph Hybrid RAG medical assistant (BM25 + FAISS + Cross-Encoder Reranker + Groq Whisper STT), Supabase persistence, and n8n doctor escalation webhooks.

## Project Structure

```text
nafas-ai-backend/
├── app/
│   ├── main.py                  # FastAPI entry point & lifespan model loader
│   ├── core/
│   │   ├── config.py            # Environment variables & model settings
│   │   └── database.py          # Supabase client + in-memory fallback
│   ├── schemas/
│   │   └── requests.py          # Pydantic request schemas
│   ├── services/
│   │   ├── xray_service.py      # DenseNet-121 + Grad-CAM++
│   │   ├── vitals_service.py    # Multi-ROI + Sliding-Window POS + Zero-Padded FFT
│   │   ├── cough_service.py     # AST Gatekeeper + NoiseReduce + Spectrogram
│   │   ├── protocols.py         # Clinical respiratory protocols & PDF exporter
│   │   └── rag_service.py       # LangGraph Hybrid RAG + Guardrails + Whisper
│   └── api/
│       └── routes.py            # REST API endpoints (/api/v1/*)
├── scripts/
│   └── download_assets.sh       # Downloads MediaPipe face_landmarker.task
├── .env.example
├── .gitignore
├── requirements.txt
├── Dockerfile
└── README.md
```

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Server status, device, and Supabase connectivity |
| `GET` | `/api/v1/patient/{patient_id}` | Fetch patient session from Supabase / local memory |
| `POST` | `/api/v1/vision/analyze-xray` | Chest X-ray classification + Grad-CAM++ heatmap |
| `POST` | `/api/v1/vitals/analyze-video` | Heart rate & respiratory rate extraction from video |
| `POST` | `/api/v1/audio/analyze-cough` | Acoustic cough classification + Mel spectrogram |
| `POST` | `/api/v1/chat/message` | Text medical triage chat (LangGraph Hybrid RAG) |
| `POST` | `/api/v1/chat/voice` | Arabic voice triage chat (Groq Whisper + Hybrid RAG) |
| `POST` | `/api/v1/triage/submit` | Submit full patient case to n8n webhook |
| `POST` | `/api/v1/doctor/decision` | Receive live doctor decision callback from n8n |

## Quick Start

```bash
cp .env.example .env
# Fill in GROQ_API_KEY, SUPABASE_URL, SUPABASE_KEY, and N8N_WEBHOOK_URL in .env

pip install -r requirements.txt
bash scripts/download_assets.sh
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

## Docker

```bash
docker build -t nafas-ai-backend .
docker run -p 8000:8000 --env-file .env nafas-ai-backend
```
