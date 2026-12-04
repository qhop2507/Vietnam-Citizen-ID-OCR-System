import threading
from pathlib import Path
from typing import Dict, List, Tuple, Union

import cv2
import numpy as np
import torch
from PIL import Image
from vietocr.tool.config import Cfg
from vietocr.tool.predictor import Predictor

from app.config import NON_OCR_FIELDS


class VietOCRService:
    """
    OCR sử dụng VietOCR với tiền xử lý ảnh cắt, tăng tương phản nhẹ (CLAHE)
    và giải mã kết hợp Greedy + Beam Search để giữ chuẩn dấu tiếng Việt.
    """

    BEAM_FIELDS = {"name", "origin_place", "current_place"}

    def __init__(
        self,
        model_path: Union[str, Path],
        device: str = "cuda",
    ):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Không tìm thấy model: {model_path}")

        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"

        config = Cfg.load_config_from_name("vgg_transformer")
        config["weights"] = str(model_path)
        config["device"] = device
        config["cnn"]["pretrained"] = False
        config["predictor"]["beamsearch"] = False

        self.predictor = Predictor(config)
        self._lock = threading.Lock()

    @staticmethod
    def preprocess_crop(image: Union[np.ndarray, Image.Image]) -> Image.Image:
        """
        Chuẩn hóa ảnh cắt trước khi đưa vào VietOCR:
        - Giữ nguyên màu gốc (không CLAHE, không BORDER_REPLICATE để tránh nhiễu hoa văn)
        - Phóng đại nhẹ lên chiều cao 36px nếu ảnh quá thấp (< 32px)
        """
        if isinstance(image, Image.Image):
            return image.convert("RGB")

        bgr = image
        if bgr.ndim == 2:
            bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)

        h, w = bgr.shape[:2]
        if 0 < h < 32:
            scale = 36.0 / float(h)
            new_w = max(1, int(round(w * scale)))
            bgr = cv2.resize(bgr, (new_w, 36), interpolation=cv2.INTER_CUBIC)

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    def predict_image_with_prob(
        self,
        image: Union[np.ndarray, Image.Image],
        use_beam: bool = False,
    ) -> Tuple[str, float]:
        """
        OCR một ảnh, trả về (text, prob).
        """
        if image is None:
            return "", 0.0
        if isinstance(image, np.ndarray) and image.size == 0:
            return "", 0.0

        try:
            pil_img = self.preprocess_crop(image)

            with self._lock:
                self.predictor.config["predictor"]["beamsearch"] = False
                res_greedy = self.predictor.predict(pil_img, return_prob=True)
                if isinstance(res_greedy, tuple):
                    text_greedy, prob = res_greedy
                else:
                    text_greedy, prob = res_greedy, 0.0

                text_greedy = "" if text_greedy is None else str(text_greedy).strip()
                prob_val = float(prob) if prob is not None else 0.0

                should_beam = use_beam or (0.45 <= prob_val < 0.93)
                if should_beam:
                    self.predictor.config["predictor"]["beamsearch"] = True
                    text_beam = self.predictor.predict(pil_img, return_prob=False)
                    self.predictor.config["predictor"]["beamsearch"] = False
                    if text_beam is not None and str(text_beam).strip():
                        return str(text_beam).strip(), prob_val

            return text_greedy, prob_val
        except Exception:
            return "", 0.0

    def predict_image(
        self,
        image: Union[np.ndarray, Image.Image],
        use_beam: bool = False,
    ) -> str:
        """
        OCR một ảnh.
        """
        text, _ = self.predict_image_with_prob(image, use_beam=use_beam)
        return text

    def predict_fields_with_conf(
        self,
        fields: Dict[str, List[np.ndarray]],
    ) -> Tuple[Dict[str, str], Dict[str, float]]:
        """
        OCR toàn bộ các trường chứa văn bản (bỏ qua face, qr, finger_print, features)
        và trả về (kết quả, điểm tin cậy trung bình từng trường).
        """
        result: Dict[str, str] = {}
        confs: Dict[str, float] = {}

        for field_name, images in fields.items():
            key = field_name.lower()
            if key in NON_OCR_FIELDS:
                continue

            use_beam = key in self.BEAM_FIELDS
            texts: List[str] = []
            probs: List[float] = []

            for image in images:
                text, prob = self.predict_image_with_prob(image, use_beam=use_beam)
                if text:
                    texts.append(text)
                    probs.append(prob)

            result[field_name] = " ".join(texts).strip()
            confs[field_name] = round(float(np.mean(probs)), 4) if probs else 0.0

        return result, confs

    def predict_fields(
        self,
        fields: Dict[str, List[np.ndarray]],
    ) -> Dict[str, str]:
        """
        OCR toàn bộ các trường chứa văn bản.
        """
        result, _ = self.predict_fields_with_conf(fields)
        return result
