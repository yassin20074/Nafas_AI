from typing import Any, Dict, Optional, Tuple
from supabase import create_client, Client
from app.core.config import settings

supabase_client: Optional[Client] = None
if settings.SUPABASE_URL and settings.SUPABASE_KEY:
    try:
        supabase_client = create_client(settings.SUPABASE_URL, settings.SUPABASE_KEY)
        print("✅ تم الاتصال بقاعدة بيانات Supabase بنجاح!")
    except Exception as e:
        print(f"⚠️ تنبيه في إعداد Supabase: {e}")
else:
    print("⚠️ متغيرات Supabase غير مضبوطة في .env — سيتم الاعتماد على الذاكرة المحلية.")

# ذاكرة احتياطية سريعة بجانب الداتابيز
patient_sessions: Dict[str, Dict[str, Any]] = {}


def sync_to_supabase(patient_id: str, column_name: str, payload_data: Any) -> bool:
    """حفظ وتحديث نتيجة كل فحص تلقائياً داخل جدول patient_sessions في Supabase."""
    patient_sessions.setdefault(patient_id, {})[column_name] = payload_data
    if supabase_client is not None:
        try:
            supabase_client.table("patient_sessions").upsert(
                {"id": patient_id, column_name: payload_data}
            ).execute()
            print(f"💾 [Supabase] تم حفظ ({column_name}) للمريض ({patient_id}) بنجاح!")
            return True
        except Exception as db_err:
            print(
                f"⚠️ [Supabase Error] فشل الحفظ في الجدول "
                f"(تأكد من أسماء الأعمدة وإلغاء RLS): {db_err}"
            )
            return False
    return False


def get_patient_record(patient_id: str) -> Tuple[Dict[str, Any], str]:
    """استرجاع ملف المريض من Supabase أو من الذاكرة المحلية كاحتياطي."""
    if supabase_client is not None:
        try:
            response = (
                supabase_client.table("patient_sessions")
                .select("*")
                .eq("id", patient_id)
                .execute()
            )
            if response.data:
                return response.data[0], "supabase"
        except Exception as e:
            print(f"⚠️ [Supabase Read Error]: {e}")
    return patient_sessions.get(patient_id, {}), "local_memory"
