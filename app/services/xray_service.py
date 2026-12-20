import os
import io
import base64
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision import transforms
from PIL import Image
from huggingface_hub import hf_hub_download, list_repo_files
from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from app.core.config import settings


class XRayService:
    """تحليل أشعة الصدر باستخدام DenseNet121 وتوليد خرائط Grad-CAM++."""

    def __init__(self):
        self.device = settings.DEVICE
        self.model = self._load_model()
        self.cam = GradCAMPlusPlus(
            model=self.model,
            target_layers=[self.model.features.denseblock4],
        )
        self.val_transforms = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self.display_crop_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
        ])
        print("✅ 1. تم تحضير موديل الأشعة (DenseNet121 + Grad-CAM++) بنجاح!")

    def _resolve_weights_path(self) -> str:
        for candidate in ["nafas_densenet121_xray_tuned.pth", "nafas_densenet121_xray.pth"]:
            if os.path.exists(candidate):
                return candidate

        print(f"⏳ جاري فحص الملفات داخل {settings.HF_XRAY_REPO_ID} على Hugging Face...")
        repo_files = list_repo_files(repo_id=settings.HF_XRAY_REPO_ID)
        pth_files = [f for f in repo_files if f.endswith(".pth")]
        if not pth_files:
            raise FileNotFoundError("❌ لا يوجد أي ملف .pth مرفوع داخل الـ Repo على Hugging Face!")
        target_filename = pth_files[0]
        print(f"⬇️ جاري تحميل الملف الموجود: {target_filename} ...")
        return hf_hub_download(repo_id=settings.HF_XRAY_REPO_ID, filename=target_filename)

    def _load_model(self):
        model = models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, 2)
        weights_path = self._resolve_weights_path()
        model.load_state_dict(torch.load(weights_path, map_location=self.device))
        return model.to(self.device).eval()

    def analyze_image(self, image_path: str) -> dict:
        raw_img = Image.open(image_path).convert("RGB")
        cropped_display_img = self.display_crop_transform(raw_img)
        input_tensor = self.val_transforms(raw_img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = F.softmax(logits, dim=1)[0]

        prob_pneumonia = probs[1].item()
        classes = ["NORMAL", "PNEUMONIA"]
        pred_idx = 1 if prob_pneumonia >= 0.50 else 0
        classification = classes[pred_idx]
        confidence_score = round(probs[pred_idx].item() * 100, 2)

        target_class = 1 if prob_pneumonia > 0.15 else pred_idx
        targets = [ClassifierOutputTarget(target_class)]
        grayscale_cam = self.cam(input_tensor=input_tensor, targets=targets, aug_smooth=True)[0, :]

        rgb_img_float = np.float32(cropped_display_img) / 255.0
        gradcam_overlay = show_cam_on_image(rgb_img_float, grayscale_cam, use_rgb=True)

        buf = io.BytesIO()
        Image.fromarray(gradcam_overlay).save(buf, format="JPEG", quality=95)
        buf.seek(0)
        gradcam_base64 = "data:image/jpeg;base64," + base64.b64encode(buf.read()).decode("utf-8")

        return {
            "classification": classification,
            "confidence_score": confidence_score,
            "gradcam_image_base64": gradcam_base64,
        }
