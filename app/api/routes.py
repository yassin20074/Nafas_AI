import os
import shutil
import httpx
from fastapi import APIRouter, UploadFile, File, Form, Request

from app.core.config import settings
from app.core.database import (
    supabase_client,
    patient_sessions,
    sync_to_supabase,
    get_patient_record,
)
from app.schemas.requests import (
    ChatTextRequest,
    TriageSubmitRequest,
    DoctorDecisionRequest,
)

router = APIRouter(prefix="/api/v1")


# =====================================================================
# Endpoint 0: Health Check & Patient Session Retrieval
# =====================================================================
@router.get("/health")
def health_check():
    return {
        "status": "online",
        "server_running": True,
        "supabase_connected": supabase_client is not None,
        "message": "Nafas AI Backend is active and all models are loaded!",
        "device": str(settings.DEVICE),
    }


@router.get("/patient/{patient_id}")
def get_patient_session(patient_id: str):
    data, source = get_patient_record(patient_id)
    return {"success": True, "source": source, "data": data}


# =====================================================================
# Endpoint 1: تحليل أشعة الصدر (DenseNet121 + Grad-CAM++)
# =====================================================================
@router.post("/vision/analyze-xray")
async def analyze_xray_endpoint(
    request: Request,
    patient_id: str = Form("demo_patient_1"),
    xray_image: UploadFile = File(...),
):
    temp_path = f"temp_xray_{xray_image.filename}"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(xray_image.file, buffer)

    try:
        xray_result = request.app.state.xray_service.analyze_image(temp_path)
        db_saved = sync_to_supabase(patient_id, "xray_result", xray_result)
        return {
            "success": True,
            "patient_id": patient_id,
            "saved_to_supabase": db_saved,
            "xray_result": xray_result,
        }
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


# =====================================================================
# Endpoint 2: المؤشرات الحيوية من الفيديو (MediaPipe + Sliding POS)
# =====================================================================
@router.post("/vitals/analyze-video")
async def analyze_vitals_endpoint(
    request: Request,
    patient_id: str = Form("demo_patient_1"),
    video_file: UploadFile = File(...),
):
    temp_path = f"temp_vitals_{video_file.filename}"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(video_file.file, buffer)

    try:
        vitals_res = request.app.state.vitals_engine.process_video(temp_path)
        vitals_payload = {
            "heart_rate_bpm": vitals_res["heart_rate_bpm"],
            "heart_rate_status": vitals_res["heart_rate_status"],
            "respiratory_rate_bpm": vitals_res["respiratory_rate_bpm"],
            "respiratory_rate_status": vitals_res["respiratory_rate_status"],
            "respiration_image_base64": vitals_res["respiration_plot_base64"],
            "hr_wave_array": vitals_res["hr_wave_array"],
            "rr_wave_array": vitals_res["rr_wave_array"],
        }

        db_payload = {k: v for k, v in vitals_payload.items() if k != "respiration_image_base64"}
        db_saved = sync_to_supabase(patient_id, "vitals_result", db_payload)

        return {
            "success": True,
            "patient_id": patient_id,
            "saved_to_supabase": db_saved,
            "vitals_result": vitals_payload,
        }
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


# =====================================================================
# Endpoint 3: تحليل صوت الكحة (AST Gatekeeper + NoiseReduce)
# =====================================================================
@router.post("/audio/analyze-cough")
async def analyze_cough_endpoint(
    request: Request,
    patient_id: str = Form("demo_patient_1"),
    audio_file: UploadFile = File(...),
):
    temp_path = f"temp_cough_{audio_file.filename}"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(audio_file.file, buffer)

    try:
        cough_res = request.app.state.cough_engine.analyze_audio(temp_path)
        cough_payload = {
            "classification": cough_res["classification"],
            "confidence_score": cough_res["confidence_score"],
            "spectral_centroid_hz": cough_res["spectral_centroid_hz"],
            "clinical_evaluation": cough_res["clinical_evaluation"],
            "spectrogram_image_base64": cough_res["spectrogram_base64"],
        }

        db_saved = sync_to_supabase(patient_id, "cough_result", cough_payload)
        return {
            "success": True,
            "patient_id": patient_id,
            "saved_to_supabase": db_saved,
            "cough_result": cough_payload,
        }
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


# =====================================================================
# Endpoint 4 (Phase 2): الشات الطبي النصي (LangGraph Hybrid RAG)
# =====================================================================
@router.post("/chat/message")
async def chat_message_endpoint(request: Request, req: ChatTextRequest):
    try:
        result_state = request.app.state.rag_service.invoke_chat(
            patient_id=req.patient_id,
            message=req.message,
        )
        rec = result_state["patient_record"]
        return {
            "success": True,
            "patient_id": req.patient_id,
            "saved_to_supabase": supabase_client is not None,
            "patient_message": req.message,
            "assistant_reply": result_state["assistant_reply"],
            "triage_status": result_state["final_triage"],
            "clinical_summary": result_state["clinical_summary"],
            "guardrail_triggered": result_state["guardrail_triggered"],
            "context_used": {
                "has_xray": bool(rec.get("xray_result")),
                "has_vitals": bool(rec.get("vitals_result")),
                "has_cough": bool(rec.get("cough_result")),
            },
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


# =====================================================================
# Endpoint 5 (Phase 2): الشات الطبي الصوتي (Whisper STT -> LangGraph RAG)
# =====================================================================
@router.post("/chat/voice")
async def chat_voice_endpoint(
    request: Request,
    patient_id: str = Form("demo_patient_1"),
    audio_file: UploadFile = File(...),
):
    temp_path = f"temp_voice_chat_{audio_file.filename}"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(audio_file.file, buffer)

    try:
        rag_service = request.app.state.rag_service
        transcribed_text = rag_service.transcribe_with_whisper(temp_path)
        result_state = rag_service.invoke_chat(
            patient_id=patient_id,
            message=transcribed_text,
        )
        rec = result_state["patient_record"]
        return {
            "success": True,
            "patient_id": patient_id,
            "saved_to_supabase": supabase_client is not None,
            "transcribed_text": transcribed_text,
            "assistant_reply": result_state["assistant_reply"],
            "triage_status": result_state["final_triage"],
            "clinical_summary": result_state["clinical_summary"],
            "guardrail_triggered": result_state["guardrail_triggered"],
            "context_used": {
                "has_xray": bool(rec.get("xray_result")),
                "has_vitals": bool(rec.get("vitals_result")),
                "has_cough": bool(rec.get("cough_result")),
            },
        }
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


# =====================================================================
# Endpoint 6 (Phase 3): الإرسال الشامل -> n8n Webhook
# =====================================================================
@router.post("/triage/submit")
async def submit_triage_to_n8n(req: TriageSubmitRequest):
    pid = req.patient_id
    patient_record, _ = get_patient_record(pid)

    if not patient_record:
        return {"success": False, "error": f"لا توجد بيانات فحص مسجلة للمريض ({pid})"}

    xray_data = patient_record.get("xray_result") or {}
    grad_cam_val = xray_data.get("gradcam_image_base64", "") if isinstance(xray_data, dict) else ""
    triage_val = patient_record.get("triage_status") or "Green"
    patient_text_val = patient_record.get("patient_text") or ""
    rag_summary_val = (
        patient_record.get("clinical_summary")
        or patient_record.get("rag_summary")
        or patient_text_val
    )

    callback_url = (
        f"{settings.PUBLIC_BASE_URL.rstrip('/')}/api/v1/doctor/decision"
        if settings.PUBLIC_BASE_URL
        else ""
    )

    n8n_payload = {
        "patient_id": pid,
        "session_id": pid,
        "patient_name": req.patient_name,
        "xray_result": xray_data,
        "grad_cam_url": grad_cam_val,
        "vitals_result": patient_record.get("vitals_result"),
        "cough_result": patient_record.get("cough_result"),
        "rag_summary": rag_summary_val,
        "patient_text": patient_text_val,
        "triage_status": triage_val,
        "doctor_chat_id": req.doctor_chat_id,
        "callback_url": callback_url,
    }

    pdf_url = None
    appointment_time = None
    n8n_status = "failed"
    n8n_raw_response = None

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(settings.N8N_WEBHOOK_URL, json=n8n_payload)
            resp.raise_for_status()
            data = resp.json()
            n8n_raw_response = data

            pdf_url = data.get("pdf_url")
            appointment_time = data.get("appointment_time")
            n8n_status = "success" if data.get("success", True) else "partial"
            print(f"✅ [n8n] تم الإرسال بنجاح للمريض ({pid}) | PDF: {pdf_url}")
    except Exception as e:
        n8n_status = f"error: {str(e)}"
        print(f"⚠️ [n8n Webhook Error]: {e}")

    return {
        "success": True,
        "patient_id": pid,
        "triage_status": triage_val,
        "n8n_status": n8n_status,
        "pdf_url": pdf_url,
        "appointment_time": appointment_time,
        "waiting_for_doctor": triage_val == "Red",
        "n8n_raw_response": n8n_raw_response,
    }


# =====================================================================
# Endpoint 7 (Phase 3): استقبال قرار الدكتور اللحظي من n8n
# =====================================================================
@router.post("/doctor/decision")
async def receive_doctor_decision(req: DoctorDecisionRequest):
    pid = req.patient_id
    decision_text = f"{req.doctor_decision} — ({req.doctor_name})"

    patient_sessions.setdefault(pid, {})["doctor_decision"] = decision_text

    saved = False
    db_error = None
    if supabase_client is not None:
        try:
            supabase_client.table("patient_sessions").upsert(
                {"id": pid, "doctor_decision": decision_text}
            ).execute()
            saved = True
            print(f"✅ [Doctor Decision] تم حفظ قرار الدكتور للمريض ({pid}) في Supabase!")
        except Exception as e:
            db_error = str(e)
            print(f"⚠️ [Supabase Update Error]: {db_error}")

    return {
        "success": True,
        "patient_id": pid,
        "doctor_decision": decision_text,
        "appointment_time": req.appointment_time,
        "pdf_url": req.pdf_url,
        "saved_to_supabase": saved,
        "supabase_error": db_error,
    }
