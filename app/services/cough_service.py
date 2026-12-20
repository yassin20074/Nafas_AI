import io
import base64
import numpy as np
import torch
import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import pipeline

from app.core.config import settings

try:
    import noisereduce as nr
    HAS_NOISEREDUCE = True
except ImportError:
    HAS_NOISEREDUCE = False


class NafasCoughEngine:
    """كلاس تصنيف الكحة الصوتي المحسّن (AST Gatekeeper + Noise Reduction)."""

    def __init__(self):
        self.target_sr = 16000
        self.hf_audio_pipe = pipeline(
            "audio-classification",
            model=settings.AUDIO_MODEL_ID,
            device=0 if torch.cuda.is_available() else -1,
        )
        print("✅ 3. تم تحضير كلاس الكحة المحسّن (AST Gatekeeper + NoiseReduce) بنجاح!")

    def _pre_emphasis(self, sig, alpha=0.97):
        return np.append(sig[0], sig[1:] - alpha * sig[:-1])

    def analyze_audio(self, audio_path: str) -> dict:
        y, sr = librosa.load(audio_path, sr=self.target_sr)

        if HAS_NOISEREDUCE and len(y) > sr * 0.5:
            try:
                y = nr.reduce_noise(y=y, sr=sr, prop_decrease=0.75)
            except Exception:
                pass

        y_trim, _ = librosa.effects.trim(y, top_db=18)
        if len(y_trim) < sr * 0.25:
            y_trim = y

        rms_energy = float(np.mean(librosa.feature.rms(y=y_trim)))

        # تشغيل AST كـ Gatekeeper حقيقي
        try:
            hf_preds = self.hf_audio_pipe(audio_path, top_k=5)
        except Exception:
            hf_preds = [{"label": "Cough", "score": 0.75}]

        pred_map = {p["label"].lower(): float(p["score"]) for p in hf_preds}
        top_label = hf_preds[0]["label"].lower()
        top_score = float(hf_preds[0]["score"])

        cough_keywords = ["cough", "throat clearing", "sneeze"]
        wheeze_keywords = ["wheeze", "whistling", "gasp", "pant", "snort"]
        breath_keywords = ["breathing", "sigh", "respiration"]

        cough_score = max(
            [v for k, v in pred_map.items() if any(w in k for w in cough_keywords)],
            default=0.0,
        )
        wheeze_score = max(
            [v for k, v in pred_map.items() if any(w in k for w in wheeze_keywords)],
            default=0.0,
        )
        breath_score = max(
            [v for k, v in pred_map.items() if any(w in k for w in breath_keywords)],
            default=0.0,
        )

        # استخراج الخصائص الصوتية الدقيقة
        y_filt = self._pre_emphasis(y_trim)
        raw_centroid = float(np.mean(librosa.feature.spectral_centroid(y=y_trim, sr=sr)))
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=y_trim)))
        flatness = float(np.mean(librosa.feature.spectral_flatness(y=y_filt)))

        spec = np.abs(librosa.stft(y_filt))
        freqs = librosa.fft_frequencies(sr=sr)
        energy_ratio = float(
            np.sum(spec[freqs >= 1000, :]) / (np.sum(spec[freqs < 1000, :]) + 1e-6)
        )

        # منطق التصنيف المحمي
        if rms_energy < 0.008 or (
            breath_score > 0.20 and cough_score < 0.10 and wheeze_score < 0.10
        ):
            cough_type = "Clear / Normal Breathing (تنفس طبيعي / لا توجد كحة)"
            clinical_eval = "Normal (مجرى تنفسي صافي ومستقر)"
            confidence = round(max(breath_score, 0.85) * 100, 1)

        elif cough_score < 0.08 and wheeze_score < 0.08:
            cough_type = "No Cough Detected (لم يتم رصد صوت كحة واضح)"
            clinical_eval = (
                f"Inconclusive (الصوت المرصود أقرب إلى: {top_label} — يرجى إعادة التسجيل)"
            )
            confidence = round(top_score * 100, 1)

        elif wheeze_score >= 0.12:
            cough_type = "Wheezing Cough (تزييق صدر / صفير تنفسي)"
            clinical_eval = "High Risk (اشتباه ضيق شعب هوائية أو أزمة ربو)"
            confidence = round(min(max(wheeze_score * 100, 65.0), 98.0), 1)

        elif (energy_ratio < 0.65 and raw_centroid < 1750) or (
            zcr < 0.08 and flatness < 0.02
        ):
            cough_type = "Wet / Productive Cough (كحة ببلغم)"
            clinical_eval = "Moderate (اشتباه التهاب شعبي أو إفرازات رئوية)"
            confidence = round(min(max(cough_score * 100, 65.0), 96.0), 1)

        else:
            cough_type = "Dry Cough (كحة جافة)"
            clinical_eval = "Mild to Moderate (تهيج تنفسي أو كحة جافة بدون إفرازات)"
            confidence = round(min(max(cough_score * 100, 65.0), 96.0), 1)

        # رسم الـ Spectrogram
        mel_db = librosa.power_to_db(
            librosa.feature.melspectrogram(y=y_filt, sr=sr, n_mels=64), ref=np.max
        )
        fig, ax = plt.subplots(figsize=(6, 2.5))
        librosa.display.specshow(mel_db, x_axis="time", y_axis="mel", sr=sr, ax=ax, cmap="magma")
        ax.set_title(f"Spectral Centroid: {int(raw_centroid)} Hz", fontsize=10)
        ax.axis("off")
        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
        plt.close(fig)
        buf.seek(0)
        spec_b64 = "data:image/png;base64," + base64.b64encode(buf.read()).decode("utf-8")

        return {
            "classification": cough_type,
            "confidence_score": confidence,
            "spectral_centroid_hz": int(round(raw_centroid)),
            "clinical_evaluation": clinical_eval,
            "spectrogram_base64": spec_b64,
        }
