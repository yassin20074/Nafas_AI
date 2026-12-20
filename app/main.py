from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.services.xray_service import XRayService
from app.services.vitals_service import NafasVitalsEngine
from app.services.cough_service import NafasCoughEngine
from app.services.rag_service import MedicalRAGService
from app.services.protocols import export_protocols_pdf
from app.api.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"⚙️ Running Nafas AI on device: {settings.DEVICE}")
    export_protocols_pdf("nafas_medical_protocols.pdf")
    app.state.xray_service = XRayService()
    app.state.vitals_engine = NafasVitalsEngine(settings.FACE_LANDMARKER_PATH)
    app.state.cough_engine = NafasCoughEngine()
    app.state.rag_service = MedicalRAGService()
    yield


app = FastAPI(
    title=settings.APP_TITLE,
    description=settings.APP_DESCRIPTION,
    version=settings.APP_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
