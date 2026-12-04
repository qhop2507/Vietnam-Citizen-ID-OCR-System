from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from ultralytics import YOLO

from app.config import (
    MULTI_LINE_FIELDS,
    NON_OCR_FIELDS,
    PADDING,
    SINGLE_LINE_FIELDS,
)


class FieldDetector:
    """
    Phát hiện các trường thông tin trên CCCD, xử lý hướng thẻ,
    lọc box trùng/cụt, padding bất đối xứng và cắt mép dòng nhãn thừa.
    """

    def __init__(
        self,
        model_path: str,
        conf: float = 0.4,
        padding: int = PADDING,
    ):
        self.model = YOLO(str(model_path))
        self.conf = conf
        self.padding = padding

    @staticmethod
    def _iou(box_a: List[float], box_b: List[float]) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0.0:
            return 0.0
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter
        return inter / union if union > 0.0 else 0.0

    def _extract_boxes(self, result) -> List[Dict[str, Any]]:
        boxes_raw: List[Dict[str, Any]] = []
        if result.boxes is None:
            return boxes_raw
        for b in result.boxes:
            cls = int(b.cls.item())
            label = self.model.names[cls]
            conf = float(b.conf.item())
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
            boxes_raw.append(
                {
                    "label": label,
                    "conf": round(conf, 4),
                    "box": [x1, y1, x2, y2],
                }
            )
        return boxes_raw

    @staticmethod
    def _needs_flip_check(boxes: List[Dict[str, Any]], w: int, h: int) -> bool:
        if len(boxes) < 5:
            return True
        for b in boxes:
            x1, y1, x2, y2 = b["box"]
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            if b["label"] == "face" and cx > 0.55 * w:
                return True
            if b["label"] == "qr" and cx < 0.45 * w and cy > 0.50 * h:
                return True
        return False

    @staticmethod
    def _has_face_left(boxes: List[Dict[str, Any]], w: int) -> bool:
        for b in boxes:
            if b["label"] == "face":
                cx = 0.5 * (b["box"][0] + b["box"][2])
                if cx < 0.45 * w:
                    return True
        return False

    @staticmethod
    def is_bottom_clipped(boxes_raw: List[Dict[str, Any]], card_h: int) -> bool:
        if card_h <= 0:
            return False
        for b in boxes_raw:
            label = b["label"]
            _, y1, _, y2 = b["box"]
            bh = y2 - y1
            if label == "face" and y2 > 0.885 * card_h:
                return True
            if label == "expire_date" and y2 > 0.980 * card_h:
                return True
            if label == "current_place" and y2 >= card_h - 4 and bh < 0.030 * card_h:
                return True
        return False

    @classmethod
    def _nms_per_class(
        cls,
        boxes: List[Dict[str, Any]],
        iou_thresh: float = 0.50,
    ) -> List[Dict[str, Any]]:
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for b in boxes:
            grouped.setdefault(b["label"], []).append(b)

        kept: List[Dict[str, Any]] = []
        for label, items in grouped.items():
            items_sorted = sorted(items, key=lambda x: x["conf"], reverse=True)
            selected: List[Dict[str, Any]] = []
            for item in items_sorted:
                if all(cls._iou(item["box"], s["box"]) <= iou_thresh for s in selected):
                    selected.append(item)
            kept.extend(selected)
        return kept

    @staticmethod
    def _sort_multiline_boxes(boxes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if len(boxes) <= 1:
            return boxes
        items = sorted(boxes, key=lambda b: 0.5 * (b["box"][1] + b["box"][3]))
        clusters: List[List[Dict[str, Any]]] = []
        for item in items:
            cy = 0.5 * (item["box"][1] + item["box"][3])
            bh = max(1.0, item["box"][3] - item["box"][1])
            placed = False
            for cluster in clusters:
                mean_cy = float(
                    np.mean([0.5 * (c["box"][1] + c["box"][3]) for c in cluster])
                )
                min_bh = min(max(1.0, c["box"][3] - c["box"][1]) for c in cluster)
                if abs(cy - mean_cy) < 0.55 * min(bh, min_bh):
                    cluster.append(item)
                    placed = True
                    break
            if not placed:
                clusters.append([item])

        clusters.sort(
            key=lambda cl: float(np.mean([0.5 * (c["box"][1] + c["box"][3]) for c in cl]))
        )
        ordered: List[Dict[str, Any]] = []
        for cl in clusters:
            cl.sort(key=lambda c: c["box"][0])
            ordered.extend(cl)
        return ordered

    @staticmethod
    def trim_vertical_bleed(crop: np.ndarray) -> np.ndarray:
        """
        Loại bỏ dòng chữ nhãn nhỏ bị lọt vào mép trên/dưới của vùng cắt văn bản
        dựa trên mật độ mực đen theo phương ngang.
        """
        if crop is None or crop.size == 0:
            return crop
        ch, cw = crop.shape[:2]
        if ch < 16 or cw < 16:
            return crop

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        thresh = float(np.percentile(gray, 32))
        ink = (gray < thresh).astype(np.float32)
        row_density = ink.mean(axis=1)
        proj = np.convolve(row_density, [0.25, 0.5, 0.25], mode="same")

        y_top = 0
        y_bot = ch

        top_start = int(0.08 * ch)
        top_end = int(0.26 * ch)
        if top_end > top_start and top_start >= 1:
            top_slice = proj[top_start:top_end]
            rel_min = int(np.argmin(top_slice))
            y_cand = top_start + rel_min
            if y_cand > 0 and proj[y_cand] < 0.028 and float(proj[:y_cand].max()) > 0.08:
                y_top = y_cand

        bot_start = int(0.78 * ch)
        bot_end = int(0.94 * ch)
        if bot_end > bot_start and bot_end < ch:
            bot_slice = proj[bot_start:bot_end]
            rel_min = int(np.argmin(bot_slice))
            y_cand = bot_start + rel_min
            if (
                y_cand + 1 < ch
                and proj[y_cand] < 0.022
                and float(proj[y_cand + 1 :].max()) > 0.08
            ):
                y_bot = y_cand + 1

        if y_bot - y_top >= max(10, int(0.45 * ch)):
            return crop[y_top:y_bot, :]
        return crop

    def detect_detailed(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Phát hiện các trường thông tin kèm tự kiểm tra xoay ngược 180 độ
        và cờ cảnh báo cắt thiếu mép dưới.
        """
        if image is None:
            raise ValueError("Input image is None.")
        if image.size == 0:
            raise ValueError("Input image is empty.")

        oriented = image
        h, w = oriented.shape[:2]

        res = self.model.predict(source=oriented, conf=self.conf, verbose=False)[0]
        raw_boxes = self._extract_boxes(res)

        if self._needs_flip_check(raw_boxes, w, h):
            rot = cv2.rotate(oriented, cv2.ROTATE_180)
            res_rot = self.model.predict(source=rot, conf=self.conf, verbose=False)[0]
            rot_boxes = self._extract_boxes(res_rot)
            if self._has_face_left(rot_boxes, w) or len(rot_boxes) >= len(raw_boxes) + 2:
                oriented = rot
                raw_boxes = rot_boxes

        bottom_clipped = self.is_bottom_clipped(raw_boxes, h)
        deduped = self._nms_per_class(raw_boxes, iou_thresh=0.50)

        by_label: Dict[str, List[Dict[str, Any]]] = {}
        for b in deduped:
            by_label.setdefault(b["label"], []).append(b)

        fields: Dict[str, List[np.ndarray]] = {}
        kept_boxes: List[Dict[str, Any]] = []

        for label, items in by_label.items():
            if label in SINGLE_LINE_FIELDS or label == "face":
                selected = [max(items, key=lambda x: x["conf"])]
            elif label in MULTI_LINE_FIELDS:
                filtered = [
                    b
                    for b in items
                    if not (b["box"][3] >= h - 3 and (b["box"][3] - b["box"][1]) < 0.024 * h)
                ]
                selected = self._sort_multiline_boxes(filtered)
            else:
                selected = sorted(
                    items,
                    key=lambda b: (b["box"][1], b["box"][0]),
                )

            for item in selected:
                x1, y1, x2, y2 = item["box"]
                bw = max(1.0, x2 - x1)
                bh = max(1.0, y2 - y1)

                if label == "qr":
                    pad_l = pad_r = pad_t = pad_b = int(0.16 * max(bw, bh))
                elif label == "face":
                    pad_l = pad_r = pad_t = pad_b = int(0.03 * bh)
                else:
                    pad_l = pad_r = max(6, int(0.28 * bh))
                    pad_t = max(1, int(0.04 * bh))
                    pad_b = max(1, int(0.04 * bh))

                cx1 = max(0, int(round(x1)) - pad_l)
                cy1 = max(0, int(round(y1)) - pad_t)
                cx2 = min(w, int(round(x2)) + pad_r)
                cy2 = min(h, int(round(y2)) + pad_b)

                crop = oriented[cy1:cy2, cx1:cx2]
                if crop is None or crop.size == 0:
                    continue

                if label not in NON_OCR_FIELDS:
                    crop = self.trim_vertical_bleed(crop)

                fields.setdefault(label, []).append(crop)
                kept_boxes.append(
                    {
                        "label": label,
                        "conf": item["conf"],
                        "box": [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
                    }
                )

        return {
            "card": oriented,
            "fields": fields,
            "boxes": kept_boxes,
            "bottom_clipped": bottom_clipped,
        }

    def detect(self, image: np.ndarray) -> Dict[str, List[np.ndarray]]:
        """
        Parameters
        ----------
        image : np.ndarray
            Ảnh CCCD sau Perspective Transform.

        Returns
        -------
        dict
            Dictionary chứa các vùng crop theo từng nhãn.
        """
        return self.detect_detailed(image)["fields"]

    def save(
        self,
        fields: Dict[str, List[np.ndarray]],
        output_dir: Path,
    ) -> None:
        """
        Lưu các ảnh crop ra thư mục.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        for label, images in fields.items():
            for index, img in enumerate(images, start=1):
                if img is None or img.size == 0:
                    continue
                filename = output_dir / f"{label}_{index}.jpg"
                cv2.imwrite(
                    str(filename),
                    img,
                    [cv2.IMWRITE_JPEG_QUALITY, 100],
                )
