import datetime
import re
import unicodedata
from typing import Dict, Optional, Tuple

from app.config import MIN_CARD_SOURCE_WIDTH, NON_OCR_FIELDS
from app.services.vn_admin import VNAdminMatcher


class PostProcessor:
    """
    Chuẩn hóa kết quả OCR của CCCD:
    - Hợp nhất dữ liệu QR (nếu có) làm nguồn chuẩn
    - Sửa lỗi ngày tháng & đối chiếu quy luật 25/40/60 tuổi
    - Kiểm tra cấu trúc 12 số CCCD & đối chiếu giới tính
    - Chuẩn hóa họ tên, quốc tịch, giới tính, loại bỏ nhãn thừa
    - Sửa dấu địa danh bằng từ điển hành chính Việt Nam 3 cấp
    """

    def __init__(self) -> None:
        self.admin_matcher = VNAdminMatcher()

    @staticmethod
    def normalize_space(text: str) -> str:
        if not text:
            return ""
        text = unicodedata.normalize("NFC", str(text))
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    @staticmethod
    def _parse_valid_date(day_s: str, month_s: str, year_s: str) -> str:
        try:
            d = int(day_s)
            m = int(month_s)
            y = int(year_s)
            if not (1900 <= y <= 2100):
                return ""
            datetime.date(y, m, d)
            return f"{d:02d}/{m:02d}/{y:04d}"
        except ValueError:
            return ""

    @staticmethod
    def normalize_date(text: str) -> str:
        """
        Chuẩn hóa ngày tháng (hỗ trợ cả lỗi mất '/' hoặc '/' bị đọc thành '1', '7', 'I', 'l', '|').
        Trả về "" nếu chuỗi không phải ngày hợp lệ.
        """
        if not text:
            return ""

        text = PostProcessor.normalize_space(text)
        if re.search(r"(?i)không\s*thời\s*hạn", text):
            return "Không thời hạn"

        clean = text.replace("-", "/").replace(".", "/").replace(" ", "")

        # 1. Định dạng chuẩn dd/mm/yyyy
        m = re.search(r"(\d{1,2})/(\d{1,2})/(\d{4})", clean)
        if m:
            res = PostProcessor._parse_valid_date(*m.groups())
            if res:
                return res

        # 2. '/' đầu bị đọc thành 1, 7, I, l, |: 25107/2028 -> 25/07/2028
        m = re.search(r"^(\d{2})[17Il|](\d{2})/(\d{4})$", clean)
        if m:
            res = PostProcessor._parse_valid_date(*m.groups())
            if res:
                return res

        # 3. '/' thứ hai bị đọc thành 1, 7, I, l, |: 02/1012035 -> 02/10/2035
        m = re.search(r"^(\d{2})/(\d{2})[17Il|](\d{4})$", clean)
        if m:
            res = PostProcessor._parse_valid_date(*m.groups())
            if res:
                return res

        # 4. Cả hai '/' bị đọc thành 1, 7, I, l, |: 2510712028
        m = re.search(r"^(\d{2})[17Il|](\d{2})[17Il|](\d{4})$", clean)
        if m:
            res = PostProcessor._parse_valid_date(*m.groups())
            if res:
                return res

        # 5. 8 chữ số liền nhau: 20101978 -> 20/10/1978
        m = re.search(r"^(\d{2})(\d{2})(\d{4})$", clean)
        if m:
            res = PostProcessor._parse_valid_date(*m.groups())
            if res:
                return res

        return ""

    @staticmethod
    def reconcile_dates(
        dob: str,
        raw_exp_norm: str,
        raw_exp_orig: str,
    ) -> str:
        """
        Kiểm tra chéo ngày sinh và ngày hết hạn theo quy luật mốc 25 / 40 / 60 tuổi của CCCD.
        """
        if raw_exp_norm == "Không thời hạn":
            return raw_exp_norm

        m_dob = re.fullmatch(r"(\d{2})/(\d{2})/(\d{4})", dob or "")
        if not m_dob:
            return raw_exp_norm

        d, m, byear = map(int, m_dob.groups())
        milestones = [y for y in (byear + 25, byear + 40, byear + 60) if y >= 2021]
        if not milestones:
            return raw_exp_norm

        if raw_exp_norm:
            m_exp = re.fullmatch(r"(\d{2})/(\d{2})/(\d{4})", raw_exp_norm)
            if m_exp:
                ed, em, ey = map(int, m_exp.groups())
                closest_my = min(milestones, key=lambda y: abs(y - ey))
                if abs(ey - closest_my) <= 2 and (ed == d or em == m or ey == closest_my):
                    fixed = PostProcessor._parse_valid_date(str(d), str(m), str(closest_my))
                    if fixed:
                        return fixed
            return raw_exp_norm

        # Nếu box expire_date có tồn tại trên thẻ nhưng bị mờ góc khiến OCR không parse được ngày
        if raw_exp_orig and str(raw_exp_orig).strip() and byear + 60 >= 2023:
            valid_after = [y for y in (byear + 25, byear + 40, byear + 60) if y >= 2023]
            if valid_after:
                fixed = PostProcessor._parse_valid_date(str(d), str(m), str(valid_after[0]))
                if fixed:
                    return fixed

        return ""

    @staticmethod
    def normalize_id(text: str) -> str:
        """
        Chuẩn hóa số CCCD (12 chữ số).
        """
        if not text:
            return ""

        text = PostProcessor.normalize_space(text).upper()
        replace_map = {
            "O": "0",
            "Q": "0",
            "D": "0",
            "I": "1",
            "L": "1",
            "|": "1",
            "S": "5",
            "B": "8",
            "Z": "2",
        }
        for old, new in replace_map.items():
            text = text.replace(old, new)

        digits = re.findall(r"\d", text)
        return "".join(digits)[:12]

    @staticmethod
    def is_valid_id(cid: str) -> bool:
        if not re.fullmatch(r"\d{12}", cid or ""):
            return False
        prov = int(cid[:3])
        return 1 <= prov <= 96

    @staticmethod
    def normalize_gender(text: str) -> str:
        if not text:
            return ""
        text = PostProcessor.normalize_space(text).upper()
        if re.search(r"\bNAM\b", text):
            return "Nam"
        if re.search(r"\b(NỮ|NU|NÜ)\b", text):
            return "Nữ"
        return ""

    @staticmethod
    def normalize_nationality(text: str, cid: str = "") -> str:
        if text:
            clean = PostProcessor.normalize_space(text).upper()
            if re.search(r"\b(VIỆT\s*NAM|VIET\s*NAM|VIỆT|VIET)\b", clean):
                return "Việt Nam"
            if not any(ch.isdigit() for ch in clean) and len(clean.split()) <= 3:
                return clean.title()
        if PostProcessor.is_valid_id(cid):
            return "Việt Nam"
        return ""

    @staticmethod
    def normalize_name(text: str) -> str:
        if not text:
            return ""
        text = PostProcessor.normalize_space(text)
        text = re.sub(r"(?i)họ\s*và\s*tên\s*[/|Il:]?\s*(full\s*name)?\s*:?", "", text)
        text = re.sub(r"(?i)full\s*name\s*:?", "", text)
        # Bỏ chữ số và ký tự đặc biệt thừa
        text = re.sub(r"[^A-Za-zÀ-ỹ\s\-]", " ", text)
        text = PostProcessor.normalize_space(text).upper()

        if len(re.sub(r"[^A-ZÀ-Ỹ]", "", text)) < 2:
            return ""

        # Sửa các họ phổ biến bị mất dấu rõ ràng khi đứng đầu tên
        surname_map = [
            (r"^NGUYEN\b", "NGUYỄN"),
            (r"^PHAM\b", "PHẠM"),
            (r"^TRAN\b", "TRẦN"),
            (r"^HUYNH\b", "HUỲNH"),
        ]
        for pat, rep in surname_map:
            text = re.sub(pat, rep, text)

        return text

    def normalize_address(self, text: str, is_origin: bool = False) -> str:
        if not text:
            return ""
        return self.admin_matcher.correct_address(text, is_origin=is_origin)

    def process(
        self,
        result: Dict,
        qr_data: Optional[Dict[str, str]] = None,
        confs: Optional[Dict[str, float]] = None,
        src_card_width: Optional[float] = None,
    ) -> Dict:
        """
        Chuẩn hóa toàn bộ kết quả OCR và hợp nhất với QR nếu có.
        """
        output = {
            k: v
            for k, v in result.items()
            if k.lower() not in (NON_OCR_FIELDS - {"qr"})
        }
        qr_fields = qr_data or {}
        confs = confs or {}

        low_res_gate = (
            src_card_width is not None
            and src_card_width < MIN_CARD_SOURCE_WIDTH
            and not qr_fields
        )

        # Hợp nhất QR làm nguồn chuẩn cho các trường có mặt trong QR
        raw_id = qr_fields.get("id") or output.get("id", "")
        raw_name = qr_fields.get("name") or output.get("name", "")
        raw_dob = qr_fields.get("dob") or output.get("dob", "")
        raw_gender = qr_fields.get("gender") or output.get("gender", "")
        raw_current = qr_fields.get("current_place") or output.get("current_place", "")
        raw_issue = qr_fields.get("issue_date") or output.get("issue_date", "")
        raw_origin = output.get("origin_place", "")
        raw_nat = output.get("nationality", "")
        raw_exp_orig = output.get("expire_date", "")

        cid = self.normalize_id(raw_id)
        name = self.normalize_name(raw_name)
        dob = self.normalize_date(raw_dob)
        if (
            not qr_fields.get("dob")
            and self.is_valid_id(cid)
            and cid[3] in "0123"
            and confs.get("id", 0.0) >= 0.88
            and dob
        ):
            m_dob = re.fullmatch(r"(\d{2})/(\d{2})/(\d{4})", dob)
            if m_dob:
                d_s, m_s, y_s = m_dob.groups()
                byear = int(y_s)
                expected_byear = (1900 if cid[3] in "01" else 2000) + int(cid[4:6])
                if byear != expected_byear and abs(byear - expected_byear) <= 9:
                    snapped = self._parse_valid_date(d_s, m_s, str(expected_byear))
                    if snapped:
                        dob = snapped

        issue_date = self.normalize_date(raw_issue)
        gender = self.normalize_gender(raw_gender)
        if not gender and len(cid) == 12 and cid[3].isdigit():
            gender = "Nam" if int(cid[3]) % 2 == 0 else "Nữ"

        exp_norm = self.normalize_date(raw_exp_orig)
        expire_date = self.reconcile_dates(dob, exp_norm, raw_exp_orig)

        nationality = self.normalize_nationality(raw_nat, cid=cid)
        origin_place = self.normalize_address(raw_origin, is_origin=True)
        if qr_fields.get("current_place"):
            current_place = self.normalize_space(raw_current)
        else:
            current_place = self.normalize_address(raw_current, is_origin=False)

        if low_res_gate:
            if not self.is_valid_id(cid) or confs.get("id", 1.0) < 0.78:
                cid = ""
            if len(name.split()) < 2 or confs.get("name", 1.0) < 0.78:
                name = ""
            if not dob or confs.get("dob", 1.0) < 0.78:
                dob = ""
            if not gender or confs.get("gender", 1.0) < 0.78:
                gender = ""
            if confs.get("nationality", 1.0) < 0.78 and not self.is_valid_id(cid):
                nationality = ""
            if confs.get("origin_place", 1.0) < 0.78:
                origin_place = ""
            if confs.get("current_place", 1.0) < 0.78:
                current_place = ""
            if not exp_norm or confs.get("expire_date", 1.0) < 0.78:
                expire_date = ""

        final_out = {
            "id": cid,
            "name": name,
            "dob": dob,
            "gender": gender,
            "nationality": nationality,
            "origin_place": origin_place,
            "current_place": current_place,
            "expire_date": expire_date,
            "issue_date": issue_date,
            "qr": self.normalize_space(output.get("qr", "")),
        }
        return final_out
