import os
import json
from typing import TypedDict, Dict, Any

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_classic.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END
from groq import Groq

from app.core.config import settings
from app.core.database import supabase_client, patient_sessions, get_patient_record
from app.services.protocols import MEDICAL_PROTOCOLS


class MedicalRAGState(TypedDict):
    patient_id: str
    user_message: str
    patient_record: Dict[str, Any]
    retrieved_context: str
    baseline_triage: str
    assistant_reply: str
    final_triage: str
    clinical_summary: str
    guardrail_triggered: bool


class MedicalRAGService:
    """LangGraph Hybrid RAG (BM25 + FAISS + Cross-Encoder) + Guardrails + Groq Whisper."""

    def __init__(self):
        print("⏳ جاري بناء LangChain Hybrid Retriever (BM25 + FAISS + Cross-Encoder Reranker)...")

        bm25_retriever = BM25Retriever.from_documents(MEDICAL_PROTOCOLS)
        bm25_retriever.k = 4

        dense_embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL_ID)
        faiss_vectorstore = FAISS.from_documents(MEDICAL_PROTOCOLS, dense_embeddings)
        faiss_retriever = faiss_vectorstore.as_retriever(search_kwargs={"k": 4})

        ensemble_retriever = EnsembleRetriever(
            retrievers=[bm25_retriever, faiss_retriever],
            weights=[0.45, 0.55],
        )

        cross_encoder_model = HuggingFaceCrossEncoder(model_name=settings.RERANKER_MODEL_ID)
        reranker_compressor = CrossEncoderReranker(model=cross_encoder_model, top_n=3)

        self.retriever = ContextualCompressionRetriever(
            base_compressor=reranker_compressor,
            base_retriever=ensemble_retriever,
        )

        self.groq_raw_client = Groq(api_key=settings.GROQ_API_KEY)
        self.llm = ChatGroq(
            groq_api_key=settings.GROQ_API_KEY,
            model_name=settings.GROQ_LLM_MODEL,
            temperature=0.2,
            model_kwargs={"response_format": {"type": "json_object"}},
        )

        self.graph = self._build_graph()
        print("✅ 4. تم تجميع LangGraph Medical Hybrid RAG + Guardrails + Whisper بنجاح!")

    def _node_load_patient_and_guardrail(self, state: MedicalRAGState) -> MedicalRAGState:
        pid = state["patient_id"]
        record, _ = get_patient_record(pid)

        xray = record.get("xray_result") or {}
        vitals = record.get("vitals_result") or {}
        cough = record.get("cough_result") or {}

        xray_cls = xray.get("classification", "UNKNOWN")
        hr = vitals.get("heart_rate_bpm", 75)
        rr = vitals.get("respiratory_rate_bpm", 16)
        cough_cls = cough.get("classification", "")

        # تحديد مستوى الخطورة الحتمي لمنع التهاون الطبي
        if (
            rr >= 28
            or hr >= 115
            or (xray_cls == "PNEUMONIA" and rr >= 24)
            or "Wheezing" in cough_cls
        ):
            triage = "Red"
        elif xray_cls == "PNEUMONIA" or rr > 20 or hr > 100 or "Wet" in cough_cls:
            triage = "Yellow"
        else:
            triage = "Green"

        return {**state, "patient_record": record, "baseline_triage": triage}

    def _node_hybrid_retrieve(self, state: MedicalRAGState) -> MedicalRAGState:
        record = state["patient_record"]
        xray = record.get("xray_result") or {}
        vitals = record.get("vitals_result") or {}
        cough = record.get("cough_result") or {}

        enriched_query = (
            f"Patient complaint: {state['user_message']}. "
            f"X-ray: {xray.get('classification', 'Not tested')}. "
            f"Heart Rate: {vitals.get('heart_rate_bpm', 'N/A')} bpm, "
            f"Respiratory Rate: {vitals.get('respiratory_rate_bpm', 'N/A')} breaths/min. "
            f"Cough: {cough.get('classification', 'Not tested')}."
        )
        reranked_docs = self.retriever.invoke(enriched_query)
        context_str = "\n---\n".join(
            [f"[{d.metadata.get('source')}]: {d.page_content}" for d in reranked_docs]
        )
        return {**state, "retrieved_context": context_str}

    def _node_generate_and_save(self, state: MedicalRAGState) -> MedicalRAGState:
        record = state["patient_record"]
        xray = record.get("xray_result") or {}
        vitals = record.get("vitals_result") or {}
        cough = record.get("cough_result") or {}
        baseline_triage = state["baseline_triage"]

        sys_prompt = f"""
أنت المساعد الطبي الذكي لمنصة "Nafas AI" المتخصصة في أمراض الجهاز التنفسي.
تحدث مع المريض بالعامية المصرية المطمئنة والواضحة بناءً على بيانات فحوصاته الفعلية والبروتوكولات الطبية:

[فحوصات المريض المسجلة في النظام]:
- أشعة الصدر (X-Ray): {xray.get('classification', 'لم تُجرَ بعد')} (نسبة الثقة: {xray.get('confidence_score', 'N/A')}%)
- نبض القلب: {vitals.get('heart_rate_bpm', 'N/A')} BPM ({vitals.get('heart_rate_status', '')})
- معدل التنفس: {vitals.get('respiratory_rate_bpm', 'N/A')} نفس/دقيقة ({vitals.get('respiratory_rate_status', '')})
- تحليل صوت الكحة: {cough.get('classification', 'لم يُجرَ بعد')} ({cough.get('clinical_evaluation', '')})

[البروتوكولات المسترجعة بعد Cross-Encoder Reranking]:
{state['retrieved_context']}

[قواعد الحماية الصارمة - Guardrails]:
1. اربط إجابتك مباشرة بأرقام وفحوصات المريض المذكورة أعلاه.
2. ممنوع وصف أي أسماء أدوية كيميائية أو مضادات حيوية أو جرعات.
3. لو درجة الخطورة الأولية هي ({baseline_triage}) أو المريض يشتكي من أعراض خطر (نهجان شديد، ألم صدر، كحة بدم)، ارفع درجة الخطورة فوراً إلى "Red".
4. أرجع النتيجة بصيغة JSON فقط بالمفاتيح التالية:
{{
  "reply": "الرد بالعامية المصرية للمريض",
  "triage_status": "Green أو Yellow أو Red",
  "clinical_summary": "ملخص طبي مختصر بالإنجليزية للتقرير الطبي والـ PDF",
  "guardrail_triggered": true أو false
}}
"""
        response = self.llm.invoke(
            [
                SystemMessage(content=sys_prompt),
                HumanMessage(content=state["user_message"]),
            ]
        )
        parsed = json.loads(response.content)

        # ضمان عدم خفض مستوى الخطورة عن الحد الحتمي المحسوب
        rank = {"Green": 1, "Yellow": 2, "Red": 3}
        final_triage = parsed.get("triage_status", baseline_triage)
        if rank.get(final_triage, 1) < rank.get(baseline_triage, 1):
            final_triage = baseline_triage

        clinical_summary = parsed.get("clinical_summary", "")

        patient_sessions.setdefault(state["patient_id"], {})["patient_text"] = state["user_message"]
        patient_sessions.setdefault(state["patient_id"], {})["triage_status"] = final_triage
        patient_sessions.setdefault(state["patient_id"], {})["clinical_summary"] = clinical_summary

        if supabase_client is not None:
            try:
                supabase_client.table("patient_sessions").upsert(
                    {
                        "id": state["patient_id"],
                        "patient_text": state["user_message"],
                        "triage_status": final_triage,
                    }
                ).execute()
                print(
                    f"💾 [Supabase] تم حفظ شكوى المريض وحالة الطوارئ "
                    f"({final_triage}) للمريض ({state['patient_id']})!"
                )
            except Exception as e:
                print(f"⚠️ [Supabase Write Error]: {e}")

        return {
            **state,
            "assistant_reply": parsed.get("reply", ""),
            "final_triage": final_triage,
            "clinical_summary": clinical_summary,
            "guardrail_triggered": bool(parsed.get("guardrail_triggered", False)),
        }

    def _build_graph(self):
        workflow = StateGraph(MedicalRAGState)
        workflow.add_node("load_and_guardrail", self._node_load_patient_and_guardrail)
        workflow.add_node("hybrid_retrieve", self._node_hybrid_retrieve)
        workflow.add_node("generate_and_save", self._node_generate_and_save)

        workflow.set_entry_point("load_and_guardrail")
        workflow.add_edge("load_and_guardrail", "hybrid_retrieve")
        workflow.add_edge("hybrid_retrieve", "generate_and_save")
        workflow.add_edge("generate_and_save", END)
        return workflow.compile()

    def invoke_chat(self, patient_id: str, message: str) -> MedicalRAGState:
        return self.graph.invoke(
            {
                "patient_id": patient_id,
                "user_message": message,
                "patient_record": {},
                "retrieved_context": "",
                "baseline_triage": "Green",
                "assistant_reply": "",
                "final_triage": "Green",
                "clinical_summary": "",
                "guardrail_triggered": False,
            }
        )

    def transcribe_with_whisper(self, audio_path: str) -> str:
        """تحويل صوت المريض بالعامية إلى نص باستخدام Groq Whisper."""
        with open(audio_path, "rb") as f:
            res = self.groq_raw_client.audio.transcriptions.create(
                file=(os.path.basename(audio_path), f.read()),
                model=settings.GROQ_WHISPER_MODEL,
                language="ar",
                prompt="مريض مصري يصف أعراض تنفسية مثل كحة، نهجان، ضيق تنفس، أو ألم صدر.",
            )
        return res.text.strip()
