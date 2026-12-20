from typing import Optional
from pydantic import BaseModel


class ChatTextRequest(BaseModel):
    patient_id: str = "demo_patient_1"
    message: str


class TriageSubmitRequest(BaseModel):
    patient_id: str = "demo_patient_1"
    patient_name: Optional[str] = "مريض Nafas AI"
    doctor_chat_id: Optional[str] = ""


class DoctorDecisionRequest(BaseModel):
    patient_id: str
    doctor_decision: str
    doctor_name: Optional[str] = "Dr. Ahmed (Pulmonology)"
    appointment_time: Optional[str] = None
    pdf_url: Optional[str] = None
