from fpdf import FPDF
from langchain_core.documents import Document

MEDICAL_PROTOCOLS = [
    Document(
        page_content=(
            "Pneumonia Protocol (WHO/MoH): Consolidation or opacity on chest X-ray (PNEUMONIA classification), "
            "accompanied by cough (dry or productive), fever, or elevated respiratory rate (>20 breaths/min). "
            "Triage: YELLOW (Moderate - Clinic Visit within 24h) if respiratory rate is 21-29 breaths/min and heart rate <110 bpm. "
            "RED (Critical - Immediate Emergency) if respiratory rate >=30 breaths/min, heart rate >=120 bpm, severe dyspnea, or cyanosis. "
            "GUARDRAIL: Never prescribe specific antibiotic names or dosages without physician examination."
        ),
        metadata={"source": "PROTO_01_PNEUMONIA", "category": "Radiology & Infection"},
    ),
    Document(
        page_content=(
            "Acute Dyspnea, Tachypnea & Tachycardia Emergency Red Flags: "
            "Normal Adult Vitals: Heart Rate 60-100 BPM; Respiratory Rate 12-20 Breaths/min. "
            "Red Flags Triggering Immediate RED Triage: Respiratory rate >28 breaths/min (severe tachypnea), "
            "heart rate >115 bpm (tachycardia) at rest, chest pain, inability to complete sentences, or coughing blood (hemoptysis). "
            "Action Required: Immediate hospital emergency evaluation and pulse oximetry check."
        ),
        metadata={"source": "PROTO_02_VITALS_RED_FLAGS", "category": "Emergency Vitals"},
    ),
    Document(
        page_content=(
            "Wheezing, Stridor & Bronchospasm Management: "
            "Acoustic Signature: High-pitched whistling/wheezing sounds during expiration or stridor during inspiration. "
            "Indicates airway narrowing, acute asthma exacerbation, or severe bronchitis. "
            "Triage: RED if accompanied by tachypnea (>24 breaths/min) or tachycardia (>110 bpm); otherwise YELLOW for urgent pulmonology review. "
            "Home Measures: Sit upright, avoid smoke/dust triggers."
        ),
        metadata={"source": "PROTO_03_WHEEZING", "category": "Acoustic & Airway"},
    ),
    Document(
        page_content=(
            "Dry vs. Productive (Wet) Cough Clinical Triage: "
            "Dry Cough (High spectral centroid >1750 Hz): Often viral upper respiratory irritation or early pneumonia. "
            "Wet/Productive Cough (Lower energy ratio <0.55): Indicates bronchial secretions or bronchitis. "
            "Triage: GREEN (Mild - Home Care) if Chest X-Ray is NORMAL, Heart Rate is 60-100 BPM, and Respiratory Rate is 12-20 Breaths/min. "
            "Safe Home Care: Warm fluids, steam inhalation, and rest."
        ),
        metadata={"source": "PROTO_04_COUGH_TRIAGE", "category": "Acoustic & Home Care"},
    ),
    Document(
        page_content=(
            "Nafas AI Clinical Safety & Anti-Hallucination Guardrails: "
            "1. Base every assessment strictly on the retrieved patient X-Ray, Vitals, and Cough data from Supabase. "
            "2. Do NOT prescribe chemical drugs, antibiotics, steroids, or exact mg dosages. "
            "3. Politely decline off-topic non-medical questions and redirect to respiratory care."
        ),
        metadata={"source": "PROTO_05_GUARDRAILS", "category": "Safety Policy"},
    ),
]


def export_protocols_pdf(output_path: str = "nafas_medical_protocols.pdf") -> str:
    """تصدير ملف PDF للبروتوكولات الطبية للرجوع إليه."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 14)
    pdf.cell(0, 10, "Nafas AI - Clinical Respiratory Protocols", ln=True, align="C")
    pdf.ln(5)
    for doc in MEDICAL_PROTOCOLS:
        pdf.set_font("Arial", "B", 11)
        pdf.cell(0, 8, f"[{doc.metadata['source']}] - {doc.metadata['category']}", ln=True)
        pdf.set_font("Arial", "", 10)
        pdf.multi_cell(0, 6, doc.page_content)
        pdf.ln(3)
    pdf.output(output_path)
    return output_path
