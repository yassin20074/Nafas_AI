import io
import base64
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from scipy.signal import butter, filtfilt, detrend
from scipy.fft import rfft, rfftfreq

from app.core.config import settings


class NafasVitalsEngine:
    """محرك المؤشرات الحيوية المحسّن (Multi-ROI + Sliding-Window POS + Zero-Padded FFT)."""

    def __init__(self, model_path: str = settings.FACE_LANDMARKER_PATH):
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        print("✅ 2. تم تحضير كلاس المؤشرات الحيوية المحسّن (Multi-ROI + Sliding POS) بنجاح!")

    def _bandpass(self, sig, low, high, fs, order=3):
        nyq = 0.5 * fs
        low_n = max(0.01, min(low / nyq, 0.99))
        high_n = max(low_n + 0.01, min(high / nyq, 0.99))
        b, a = butter(order, [low_n, high_n], btype="band")
        return filtfilt(b, a, sig)

    def _extract_roi_rgb(self, rgb_frame, lm, pts, w, h):
        xs = [int(lm[i].x * w) for i in pts]
        ys = [int(lm[i].y * h) for i in pts]
        x1, x2 = max(0, min(xs)), min(w, max(xs))
        y1, y2 = max(0, min(ys)), min(h, max(ys))
        if x2 <= x1 or y2 <= y1:
            return None
        roi = rgb_frame[y1:y2, x1:x2]
        if roi.size == 0:
            return None
        return np.mean(roi.reshape(-1, 3), axis=0)

    def _pos_sliding_window(self, rgb_signals, fs):
        """خوارزمية POS الأصلية بنافذة متحركة (1.6 ثانية) لمقاومة الحركة وتغير الإضاءة."""
        rgb = np.array(rgb_signals, dtype=np.float64)
        n_samples = len(rgb)
        win_len = max(int(round(1.6 * fs)), 10)
        h_signal = np.zeros(n_samples, dtype=np.float64)

        for t in range(n_samples - win_len + 1):
            window = rgb[t : t + win_len]
            mean_rgb = np.mean(window, axis=0) + 1e-6
            cn = window / mean_rgb
            s1 = cn[:, 1] - cn[:, 2]
            s2 = cn[:, 1] + cn[:, 2] - 2.0 * cn[:, 0]
            alpha = (np.std(s1) + 1e-6) / (np.std(s2) + 1e-6)
            h_win = s1 + alpha * s2
            h_signal[t : t + win_len] += h_win - np.mean(h_win)

        return self._bandpass(detrend(h_signal), 0.75, 3.0, fs)

    def process_video(self, video_path: str) -> dict:
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or fps > 120 or np.isnan(fps):
            fps = 25.0

        # 3 مناطق غنية بالشعيرات الدموية: الجبهة + الخد الأيسر + الخد الأيمن
        forehead_pts = [10, 67, 109, 151, 338, 297]
        left_cheek_pts = [117, 118, 101, 36, 205, 50]
        right_cheek_pts = [346, 347, 330, 266, 425, 280]

        rgb_signals, resp_motion = [], []
        last_valid_rgb = None
        last_valid_resp = None
        detected_frames = 0
        total_frames = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            total_frames += 1
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            res = self.landmarker.detect(mp_image)

            if res.face_landmarks:
                detected_frames += 1
                lm = res.face_landmarks[0]
                rois = [
                    self._extract_roi_rgb(rgb_frame, lm, forehead_pts, w, h),
                    self._extract_roi_rgb(rgb_frame, lm, left_cheek_pts, w, h),
                    self._extract_roi_rgb(rgb_frame, lm, right_cheek_pts, w, h),
                ]
                valid_rois = [r for r in rois if r is not None]
                if valid_rois:
                    avg_rgb = np.mean(valid_rois, axis=0).tolist()
                    last_valid_rgb = avg_rgb
                    rgb_signals.append(avg_rgb)
                elif last_valid_rgb is not None:
                    rgb_signals.append(last_valid_rgb)

                # استخدام متوسط نقاط ثابتة في الوجه لتقليل تشويش حركة الفك
                resp_y = float(np.mean([lm[152].y, lm[10].y, lm[1].y]) * h)
                last_valid_resp = resp_y
                resp_motion.append(resp_y)
            else:
                if last_valid_rgb is not None:
                    rgb_signals.append(last_valid_rgb)
                    resp_motion.append(last_valid_resp)

        cap.release()
        if len(rgb_signals) < int(fps * 3) or detected_frames < int(total_frames * 0.3):
            raise ValueError(
                "لم يتم رصد الوجه بوضوح لفترة كافية، يرجى تسجيل 10 ثوانٍ في إضاءة جيدة."
            )

        # 1. حساب نبض القلب بـ Sliding-Window POS + Hann Window + Zero-Padding FFT
        pulse_sig = self._pos_sliding_window(rgb_signals, fps)
        n_fft = 4096
        hr_win = pulse_sig * np.hanning(len(pulse_sig))
        fft_hr = np.abs(rfft(hr_win, n=n_fft))
        freqs_hr = rfftfreq(n_fft, 1.0 / fps)
        v_hr = np.where((freqs_hr >= 0.75) & (freqs_hr <= 3.0))[0]
        hr_bpm = (
            int(round(freqs_hr[v_hr[np.argmax(fft_hr[v_hr])]] * 60.0))
            if len(v_hr) > 0
            else 75
        )

        # 2. حساب معدل التنفس بـ Hann Window + Zero-Padding FFT
        rr_wave = self._bandpass(
            detrend(np.array(resp_motion, dtype=np.float64)), 0.15, 0.60, fps, order=2
        )
        rr_win = rr_wave * np.hanning(len(rr_wave))
        fft_rr = np.abs(rfft(rr_win, n=n_fft))
        freqs_rr = rfftfreq(n_fft, 1.0 / fps)
        v_rr = np.where((freqs_rr >= 0.15) & (freqs_rr <= 0.60))[0]
        rr_bpm = (
            int(round(freqs_rr[v_rr[np.argmax(fft_rr[v_rr])]] * 60.0))
            if len(v_rr) > 0
            else 16
        )

        hr_status = (
            "Normal"
            if 60 <= hr_bpm <= 100
            else ("Tachycardia (مرتفع)" if hr_bpm > 100 else "Bradycardia (منخفض)")
        )
        rr_status = (
            "Normal"
            if 12 <= rr_bpm <= 20
            else ("Tachypnea (سرعة تنفس)" if rr_bpm > 20 else "Bradypnea (بطء تنفس)")
        )

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3))
        ax1.plot(pulse_sig[:120], color="#e11d48", linewidth=2.2)
        ax1.set_title(f"Heart Pulse Wave ({hr_bpm} BPM)")
        ax1.grid(True, alpha=0.3)

        ax2.plot(rr_wave[:150], color="#0284c7", linewidth=2.2)
        ax2.set_title(f"Respiratory Wave ({rr_bpm} Breaths/min)")
        ax2.grid(True, alpha=0.3)
        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        respiration_image_b64 = "data:image/png;base64," + base64.b64encode(buf.read()).decode("utf-8")

        return {
            "heart_rate_bpm": hr_bpm,
            "heart_rate_status": hr_status,
            "respiratory_rate_bpm": rr_bpm,
            "respiratory_rate_status": rr_status,
            "respiration_plot_base64": respiration_image_b64,
            "hr_wave_array": [round(float(x), 4) for x in pulse_sig[:100].tolist()],
            "rr_wave_array": [round(float(x), 4) for x in rr_wave[:100].tolist()],
        }
