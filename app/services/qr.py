import re
from pathlib import Path
from typing import Dict, List, Optional, Union

import cv2
import numpy as np

try:
    import zxingcpp
except ImportError:  # pragma: no cover
    zxingcpp = None


class QRService:
    """
    Dịch vụ đọc mã QR trên CCCD kết hợp zxing-cpp và OpenCV QRCodeDetector,
    có tiền xử lý viền trắng (quiet zone), phóng đại và tăng tương phản.
    """

    def __init__(self):
        self.detector = cv2.QRCodeDetector()

    @staticmethod
    def _pad_white(img: np.ndarray, border: int = 24) -> np.ndarray:
        val = 255 if img.ndim == 2 else (255, 255, 255)
        return cv2.copyMakeBorder(
            img,
            border,
            border,
            border,
            border,
            borderType=cv2.BORDER_CONSTANT,
            value=val,
        )

    def _try_decode(self, img: np.ndarray) -> str:
        if img is None or img.size == 0:
            return ""

        if zxingcpp is not None:
            for binarizer in (
                zxingcpp.Binarizer.LocalAverage,
                zxingcpp.Binarizer.GlobalHistogram,
            ):
                try:
                    results = zxingcpp.read_barcodes(
                        img,
                        formats=zxingcpp.BarcodeFormat.QRCode,
                        try_rotate=True,
                        try_downscale=True,
                        binarizer=binarizer,
                    )
                    for res in results:
                        text = (res.text or "").strip()
                        if text:
                            return text
                except Exception:
                    pass

        try:
            text, _, _ = self.detector.detectAndDecode(img)
            if text and text.strip():
                return text.strip()
        except Exception:
            pass

        return ""

    def decode_image(self, image: np.ndarray) -> str:
        """
        Đọc QR từ ảnh qua nhiều biến thể tiền xử lý.
        """
        if image is None or image.size == 0:
            return ""

        try:
            gray = (
                cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                if image.ndim == 3
                else image.copy()
            )

            # 1. Grayscale + quiet zone 24px
            text = self._try_decode(self._pad_white(gray, 24))
            if text:
                return text

            # 2. Upscale 2.0x + unsharp mask + 24px white border
            up = cv2.resize(
                gray,
                None,
                fx=2.0,
                fy=2.0,
                interpolation=cv2.INTER_CUBIC,
            )
            blur = cv2.GaussianBlur(up, (0, 0), 1.2)
            sharp = cv2.addWeighted(up, 1.6, blur, -0.6, 0)
            text = self._try_decode(self._pad_white(sharp, 24))
            if text:
                return text

            # 3. CLAHE + 24px white border
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            text = self._try_decode(self._pad_white(enhanced, 24))
            if text:
                return text

            # 4. Upscale 2.0x + Adaptive Gaussian threshold
            adap = cv2.adaptiveThreshold(
                up,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                31,
                7,
            )
            text = self._try_decode(self._pad_white(adap, 24))
            if text:
                return text

            # 5. Upscale 2.0x + Otsu threshold
            _, otsu = cv2.threshold(
                up,
                0,
                255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU,
            )
            text = self._try_decode(self._pad_white(otsu, 24))
            if text:
                return text

            return ""
        except Exception:
            return ""

    def decode_file(self, image_path: Union[str, Path]) -> str:
        """
        Đọc QR từ file ảnh.
        """
        image_path = Path(image_path)
        if not image_path.exists():
            return ""
        image = cv2.imread(str(image_path))
        if image is None:
            return ""
        return self.decode_image(image)

    def decode_fields(
        self,
        fields: Dict[str, List[np.ndarray]],
        card_image: Optional[np.ndarray] = None,
    ) -> str:
        """
        Đọc QR từ kết quả Field Detector, fallback sang góc trên-phải của thẻ nếu cần.
        """
        images = fields.get("qr") or []
        for image in images:
            text = self.decode_image(image)
            if text:
                return text

        if card_image is not None and card_image.size > 0:
            h, w = card_image.shape[:2]
            roi = card_image[0 : int(0.35 * h), int(0.65 * w) : w]
            text = self.decode_image(roi)
            if text:
                return text

        return ""

    @staticmethod
    def _fmt_qr_date(s: str) -> str:
        s = s.strip()
        if re.fullmatch(r"\d{8}", s):
            return f"{s[:2]}/{s[2:4]}/{s[4:]}"
        return s

    @staticmethod
    def parse_cccd_qr(qr_text: str) -> Dict[str, str]:
        """
        Tách chuỗi QR chuẩn CCCD Việt Nam:
        id | old_cmnd | name | ddmmyyyy | gender | current_place | issue_ddmmyyyy
        (Hỗ trợ cả định dạng 6 phần khi không có cột old_cmnd).
        """
        if not qr_text or "|" not in qr_text:
            return {}

        parts = [p.strip() for p in qr_text.split("|")]
        parsed: Dict[str, str] = {}

        if len(parts) >= 7:
            cid, _, name, dob, gender, addr, issue_date = parts[:7]
        elif len(parts) == 6:
            # Kiểm tra vị trí ngày sinh ddmmyyyy ở index 2 hay 3
            if re.fullmatch(r"\d{8}", parts[2]):
                cid, name, dob, gender, addr, issue_date = parts
            else:
                cid, _, name, dob, gender, addr = parts
                issue_date = ""
        else:
            return {}

        if cid:
            parsed["id"] = cid
        if name:
            parsed["name"] = name
        if dob:
            parsed["dob"] = QRService._fmt_qr_date(dob)
        if gender:
            parsed["gender"] = gender
        if addr:
            parsed["current_place"] = addr
        if issue_date:
            parsed["issue_date"] = QRService._fmt_qr_date(issue_date)

        return parsed
