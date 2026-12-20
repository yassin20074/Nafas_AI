import os
import torch
from dotenv import load_dotenv

load_dotenv()


class Settings:
    APP_TITLE: str = "Nafas AI"
    APP_DESCRIPTION: str = "Multimodal Respiratory Screening & Triage Backend APIs"
    APP_VERSION: str = "1.1.0"

    DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Hugging Face & Local Model Assets
    HF_XRAY_REPO_ID: str = os.getenv(
        "HF_XRAY_REPO_ID", "yassinsanadai/nafas-ai-chest-xray-densenet121"
    )
    FACE_LANDMARKER_PATH: str = os.getenv("FACE_LANDMARKER_PATH", "face_landmarker.task")
    AUDIO_MODEL_ID: str = os.getenv(
        "AUDIO_MODEL_ID", "MIT/ast-finetuned-audioset-10-10-0.4593"
    )
    EMBEDDING_MODEL_ID: str = os.getenv(
        "EMBEDDING_MODEL_ID", "sentence-transformers/all-MiniLM-L6-v2"
    )
    RERANKER_MODEL_ID: str = os.getenv(
        "RERANKER_MODEL_ID", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    # Groq LLM & Whisper STT
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_LLM_MODEL: str = os.getenv("GROQ_LLM_MODEL", "openai/gpt-oss-20b")
    GROQ_WHISPER_MODEL: str = os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")

    # Supabase
    SUPABASE_URL: str = os.getenv("SUPABASE_URL", "")
    SUPABASE_KEY: str = os.getenv("SUPABASE_KEY", "")

    # n8n Integration & Public Callback URL
    N8N_WEBHOOK_URL: str = os.getenv(
        "N8N_WEBHOOK_URL",
        "https://n8n.aiworkflows.id/webhook-test/nafas-ai/report-and-book",
    )
    PUBLIC_BASE_URL: str = os.getenv("PUBLIC_BASE_URL", "")


settings = Settings()
