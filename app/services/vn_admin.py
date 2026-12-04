import json
import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from rapidfuzz import fuzz
import vietnam_provinces

_ADMIN_PREFIX_RE = re.compile(
    r"^(Tỉnh|Thành\s+phố|Thị\s+xã|Thị\s+trấn|Quận|Huyện|Phường|Xã|"
    r"TP\.?|TX\.?|TT\.?|Q\.?|H\.?|P\.?|X\.?)\s+(.+)$",
    re.IGNORECASE,
)

_EXPLICIT_PREFIX_RE = re.compile(
    r"^(Thành\s+phố|Thị\s+xã|Thị\s+trấn|Quận|Huyện|Phường|Xã|"
    r"TP\.?|TX\.?|TT\.?)\b",
    re.IGNORECASE,
)

_LABEL_BLEED_PATTERNS = [
    re.compile(r"quê\s*quán\s*[/|Il:]?\s*(place\s*of\s*origin)?\s*:?", re.IGNORECASE),
    re.compile(r"place\s*of\s*origin\s*:?", re.IGNORECASE),
    re.compile(r"nơi\s*thường\s*trú\s*[/|Il:]?\s*(place\s*of\s*residence)?\s*:?", re.IGNORECASE),
    re.compile(r"place\s*of\s*residence\s*:?", re.IGNORECASE),
    re.compile(r"họ\s*và\s*tên\s*[/|Il:]?\s*(full\s*name)?\s*:?", re.IGNORECASE),
    re.compile(r"full\s*name\s*:?", re.IGNORECASE),
    re.compile(r"có\s*giá\s*trị\s*đến\s*:?", re.IGNORECASE),
    re.compile(r"date\s*of\s*expiry\s*:?", re.IGNORECASE),
]


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text or "")


_TONE_REPAIRS = [
    ("oà", "òa"), ("oá", "óa"), ("oả", "ỏa"), ("oã", "õa"), ("oạ", "ọa"),
    ("Oà", "Òa"), ("Oá", "Óa"), ("Oả", "Ỏa"), ("Oã", "Õa"), ("Oạ", "Ọa"),
    ("uỳ", "ùy"), ("uý", "úy"), ("uỷ", "ủy"), ("uỹ", "ũy"), ("uỵ", "ụy"),
    ("Uỳ", "Ùy"), ("Uý", "Úy"), ("Uỷ", "Ủy"), ("Uỹ", "Ũy"), ("Uỵ", "Ụy"),
]


def normalize_vn_tone(text: str) -> str:
    """Chuẩn hóa vị trí dấu thanh kiểu mới (Hòa, Thủy) khớp chữ in trên CCCD."""
    s = nfc(text)
    for old, new in _TONE_REPAIRS:
        s = re.sub(rf"(?<![Qq]){old}\b", new, s)
    return s


def ascii_fold(text: str) -> str:
    s = nfc(text).replace("Đ", "D").replace("đ", "d")
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", s).lower().strip()


def strip_admin_prefix(name: str) -> Tuple[str, str, bool]:
    """
    Tách tiền tố hành chính khỏi tên (nếu có).
    Trả về (prefix, core_name, is_numeric_core).
    """
    s = nfc(name).strip()
    m = _ADMIN_PREFIX_RE.match(s)
    if not m:
        return "", s, s.isdigit()
    prefix, rest = m.group(1).strip(), m.group(2).strip()
    if rest.isdigit():
        return prefix, s, True
    return prefix, rest, False


def dual_score(query: str, candidate: str) -> float:
    q_nfc = nfc(query).lower().strip()
    c_nfc = nfc(candidate).lower().strip()
    q_asc = ascii_fold(query)
    c_asc = ascii_fold(candidate)
    if not q_asc or not c_asc:
        return 0.0
    return 0.65 * fuzz.ratio(q_nfc, c_nfc) + 0.35 * fuzz.ratio(q_asc, c_asc)


@dataclass
class _Entry:
    full_name: str
    core_name: str
    prefix: str
    is_numeric: bool
    display_province: str = ""
    aliases: Tuple[str, ...] = ()


class VNAdminMatcher:
    """
    Bộ đối chiếu và sửa dấu địa danh hành chính Việt Nam 3 cấp (63 Tỉnh/Thành - Quận/Huyện - Phường/Xã).
    """

    def __init__(self) -> None:
        raw = json.loads(vietnam_provinces.NESTED_DIVISIONS_JSON_PATH.read_text("utf-8"))

        self.provinces: List[Tuple[int, _Entry]] = []
        self.districts_by_prov: Dict[int, List[Tuple[int, _Entry]]] = {}
        self.wards_by_dist: Dict[int, List[_Entry]] = {}

        for p in raw:
            p_code = int(p["code"])
            p_full = normalize_vn_tone(p["name"])
            p_prefix, p_core, p_num = strip_admin_prefix(p_full)
            if p_core == "Hồ Chí Minh":
                disp = "TP. Hồ Chí Minh"
                p_aliases = ("Hồ Chí Minh", "TP. Hồ Chí Minh", "TP Hồ Chí Minh", "TPHCM", "TP.HCM")
            elif p_core == "Bà Rịa - Vũng Tàu":
                disp = "Bà Rịa - Vũng Tàu"
                p_aliases = ("Bà Rịa - Vũng Tàu", "Bà Rịa Vũng Tàu", "BR-VT")
            else:
                disp = p_core
                p_aliases = (p_core, p_full)

            self.provinces.append(
                (
                    p_code,
                    _Entry(
                        full_name=p_full,
                        core_name=p_core,
                        prefix=p_prefix,
                        is_numeric=p_num,
                        display_province=disp,
                        aliases=p_aliases,
                    ),
                )
            )

            d_list: List[Tuple[int, _Entry]] = []
            for d in p.get("districts", []):
                d_code = int(d["code"])
                d_full = normalize_vn_tone(d["name"])
                d_prefix, d_core, d_num = strip_admin_prefix(d_full)
                d_aliases = [d_core, d_full]
                if d_core == "Gò Công":
                    d_aliases.extend(["Thị xã Gò Công", "Thành phố Gò Công"])
                elif d_core == "Đống Đa":
                    d_aliases.extend(["ĐĐa", "Đa", "Quận Đống Đa"])
                elif d_core == "Thủ Đức":
                    d_aliases.extend(["Quận 2", "Quận 9", "Quận Thủ Đức", "Thành phố Thủ Đức"])

                d_list.append(
                    (
                        d_code,
                        _Entry(
                            full_name=d_full,
                            core_name=d_core,
                            prefix=d_prefix,
                            is_numeric=d_num,
                            aliases=tuple(d_aliases),
                        ),
                    )
                )

                w_list: List[_Entry] = []
                for w in d.get("wards", []):
                    w_full = normalize_vn_tone(w["name"])
                    w_prefix, w_core, w_num = strip_admin_prefix(w_full)
                    w_aliases = [w_core, w_full]
                    if w_num and w_prefix:
                        # Hỗ trợ cả Phường 8 và Phường 08
                        num_m = re.search(r"(\d+)$", w_core)
                        if num_m:
                            n = int(num_m.group(1))
                            w_aliases.append(f"{w_prefix} {n:02d}")
                            w_aliases.append(f"{w_prefix} {n}")
                    w_list.append(
                        _Entry(
                            full_name=w_full,
                            core_name=w_core,
                            prefix=w_prefix,
                            is_numeric=w_num,
                            aliases=tuple(w_aliases),
                        )
                    )
                self.wards_by_dist[d_code] = w_list

            self.districts_by_prov[p_code] = d_list

    @staticmethod
    def _clean_raw_address(raw_text: str) -> str:
        text = nfc(raw_text)
        text = re.sub(r"\s+", " ", text).strip()

        for pat in _LABEL_BLEED_PATTERNS:
            text = pat.sub("", text)

        # Loại bỏ chuỗi số dài bị OCR bịa ở cuối (vd: "Áp Hiệp Hòa 0310100000")
        text = re.sub(r"\s+\d{6,}$", "", text)
        # Loại bỏ ký tự rác ở đầu
        text = re.sub(r"^[^0-9A-Za-zÀ-ỹ]+", "", text)
        # Loại bỏ số 0 đứng riêng lẻ sau chữ cái (vd: "Bình Xuân 0,")
        text = re.sub(r"(?<=[A-Za-zÀ-ỹ])\s+0(?=\s*,|\s*$)", "", text)

        # Chuẩn hóa tiền tố ấp / viết tắt
        text = re.sub(r"(?i)\bapic\b", "Ấp 1C", text)
        text = re.sub(r"(?i)(^|,\s*)(?:áp|ap|âp|ăp)\b", r"\1Ấp", text)

        text = re.sub(r"\s*,\s*", ", ", text)
        text = re.sub(r"^[,;\s]+|[,;\s]+$", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    @staticmethod
    def _match_entry(
        query: str,
        entries: List[_Entry],
        threshold: float,
    ) -> Tuple[Optional[_Entry], float]:
        q_clean = nfc(query).strip()
        if not q_clean:
            return None, 0.0
        _, q_core, _ = strip_admin_prefix(q_clean)

        best_entry: Optional[_Entry] = None
        best_score = 0.0
        for entry in entries:
            s_max = 0.0
            for cand in (entry.core_name, entry.full_name, *entry.aliases):
                s = max(dual_score(q_clean, cand), dual_score(q_core, cand))
                if s > s_max:
                    s_max = s
            if s_max > best_score:
                best_score = s_max
                best_entry = entry

        if best_entry is not None and best_score >= threshold:
            return best_entry, best_score
        return None, best_score

    def _match_province(self, seg: str) -> Tuple[Optional[int], Optional[_Entry], float]:
        q_clean = re.sub(r"(?i)^tp\.?\s*hcm$|^tphcm$", "TP. Hồ Chí Minh", nfc(seg).strip())
        _, q_core, _ = strip_admin_prefix(q_clean)

        best_code: Optional[int] = None
        best_entry: Optional[_Entry] = None
        best_score = 0.0
        for p_code, entry in self.provinces:
            s_max = 0.0
            for cand in (entry.core_name, entry.full_name, *entry.aliases):
                s = max(dual_score(q_clean, cand), dual_score(q_core, cand))
                if s > s_max:
                    s_max = s
            if s_max > best_score:
                best_score = s_max
                best_code = p_code
                best_entry = entry

        if best_entry is not None and best_score >= 78.0:
            return best_code, best_entry, best_score
        return None, None, best_score

    def _split_missing_comma_province(self, parts: List[str]) -> List[str]:
        if not parts:
            return parts
        last = parts[-1]
        words = last.split()
        if len(words) < 4:
            return parts
        # Kiểm tra 2 hoặc 3 từ cuối có khớp tên Tỉnh/Thành (vd: "Có Đã Cần Thọ")
        for k in (3, 2):
            if len(words) <= k:
                continue
            tail = " ".join(words[-k:])
            _, entry, score = self._match_province(tail)
            if entry is not None and score >= 82.0:
                head = " ".join(words[:-k]).strip()
                if head:
                    return parts[:-1] + [head, tail]
        return parts

    def _match_district(
        self,
        seg: str,
        province_code: int,
    ) -> Tuple[Optional[int], Optional[_Entry], float]:
        q = nfc(seg).strip()
        # Mở rộng một số viết tắt hay gặp
        q_norm = re.sub(r"(?i)^đđa$", "Đống Đa", q)
        q_norm = re.sub(r"(?i)^tp\.?\s+", "Thành phố ", q_norm)
        q_norm = re.sub(r"(?i)^tx\.?\s+", "Thị xã ", q_norm)
        q_norm = re.sub(r"(?i)^q\.?\s+", "Quận ", q_norm)
        q_norm = re.sub(r"(?i)^h\.?\s+", "Huyện ", q_norm)

        candidates = self.districts_by_prov.get(province_code, [])
        entries = [e for _, e in candidates]
        best_code: Optional[int] = None
        best_entry: Optional[_Entry] = None
        best_score = 0.0

        _, q_core, _ = strip_admin_prefix(q_norm)
        for d_code, entry in candidates:
            s_max = 0.0
            for cand in (entry.core_name, entry.full_name, *entry.aliases):
                s = max(dual_score(q_norm, cand), dual_score(q_core, cand))
                if s > s_max:
                    s_max = s
            if s_max > best_score:
                best_score = s_max
                best_code = d_code
                best_entry = entry

        if best_entry is not None and best_score >= 74.0:
            return best_code, best_entry, best_score
        return None, None, best_score

    @staticmethod
    def _format_district(raw_seg: str, entry: _Entry) -> str:
        raw_norm = nfc(raw_seg).strip()
        if entry.is_numeric:
            return entry.full_name
        # Xử lý riêng Gò Công (CCCD cũ thường in "Thị xã Gò Công")
        if entry.core_name == "Gò Công":
            if re.match(r"(?i)^(thị\s*xã|tx\.?|xã)\b", raw_norm):
                return "Thị xã Gò Công"
            if re.match(r"(?i)^(thành\s*phố|tp\.?)\b", raw_norm):
                return "Thành phố Gò Công"
            return "Thị xã Gò Công"

        if _EXPLICIT_PREFIX_RE.match(raw_norm):
            return entry.full_name
        return entry.core_name

    @staticmethod
    def _format_ward(raw_seg: str, entry: _Entry) -> str:
        raw_norm = nfc(raw_seg).strip()
        if entry.is_numeric:
            # Giữ số 0 ở đầu nếu người dùng/ảnh gốc viết "Phường 08"
            m_in = re.search(r"(\d+)$", raw_norm)
            m_en = re.search(r"(\d+)$", entry.core_name)
            if m_in and m_en and int(m_in.group(1)) == int(m_en.group(1)):
                if len(m_in.group(1)) == 2 and m_in.group(1).startswith("0"):
                    return f"{entry.prefix} {m_in.group(1)}"
            return entry.full_name

        if _EXPLICIT_PREFIX_RE.match(raw_norm):
            return entry.full_name

        # Nếu là Thị trấn và đoạn gốc có các chữ nhiễu đứng trước (vd: "% Văn Có Đó")
        if entry.prefix.lower() == "thị trấn":
            core_words = len(entry.core_name.split())
            raw_words = len(raw_norm.split())
            if raw_words > core_words:
                return entry.full_name
        return entry.core_name

    def _match_ward_in_segment(
        self,
        seg: str,
        district_code: int,
        is_origin: bool,
    ) -> str:
        wards = self.wards_by_dist.get(district_code, [])
        if not wards:
            return seg

        seg_clean = nfc(seg).strip()
        seg_norm = re.sub(r"(?i)^p\.?\s+", "Phường ", seg_clean)
        seg_norm = re.sub(r"(?i)^x\.?\s+", "Xã ", seg_norm)
        seg_norm = re.sub(r"(?i)^tt\.?\s+", "Thị trấn ", seg_norm)

        _, q_core, _ = strip_admin_prefix(seg_norm)
        if not is_origin:
            full_candidates = [
                w for w in wards if len(w.core_name.split()) == len(q_core.split())
            ]
        else:
            full_candidates = wards

        entry, _ = self._match_entry(seg_norm, full_candidates, threshold=75.0)
        if entry is not None:
            return self._format_ward(seg_norm, entry)

        # Với nơi thường trú dài (vd: "Ấp 1 Bình Xuân", "12 Hàng Nón Hàng Gai", "Khu Tràng Vụ Trà Cố"),
        # hoặc tên thị trấn bị mất chữ đầu ("Trần Có Đó", "Văn Có Đó" -> "Thị trấn Cờ Đỏ"),
        # thử khớp phần đuôi k từ cuối với tên xã/phường trong huyện.
        words = seg_clean.split()
        if len(words) >= 2:
            best_w: Optional[_Entry] = None
            best_k = 0
            best_s = 0.0
            for k in (4, 3, 2, 1):
                if len(words) <= k:
                    continue
                tail = " ".join(words[-k:])
                thresh = 88.0 if k == 1 else 76.0
                for w in wards:
                    if len(w.core_name.split()) != k:
                        continue
                    if k == 1 and w.is_numeric:
                        continue
                    s = dual_score(tail, w.core_name)
                    if s >= thresh and s > best_s:
                        best_s = s
                        best_w = w
                        best_k = k
            if best_w is not None:
                if best_w.prefix.lower() == "thị trấn" and (
                    is_origin
                    or (
                        len(words) - best_k <= 2
                        and re.match(r"^(thị|trấn|trần|văn|tt\.?)$", words[0], re.IGNORECASE)
                    )
                ):
                    return best_w.full_name
                if not is_origin:
                    prefix_part = " ".join(words[:-best_k]).strip().rstrip(",")
                    m_wtype = re.search(r"(?i)\b(phường|xã|thị\s+trấn)$", prefix_part)
                    if m_wtype:
                        prefix_rest = prefix_part[: m_wtype.start()].strip().rstrip(",")
                        return (
                            f"{prefix_rest}, {best_w.full_name}"
                            if prefix_rest
                            else best_w.full_name
                        )
                    return f"{prefix_part}, {best_w.core_name}".strip()

        return seg_clean

    def correct_address(self, raw_text: str, is_origin: bool = False) -> str:
        """
        Chuẩn hóa và sửa dấu tiếng Việt cho quê quán / nơi thường trú
        theo thứ tự phân cấp Tỉnh -> Huyện -> Xã.
        """
        cleaned = self._clean_raw_address(raw_text)
        if not cleaned:
            return ""

        parts = [p.strip() for p in cleaned.split(",") if p.strip()]
        if not parts:
            return ""

        parts = self._split_missing_comma_province(parts)

        # Bước A: Tỉnh/Thành (phân đoạn cuối)
        prov_code, prov_entry, _ = self._match_province(parts[-1])
        if prov_entry is None or prov_code is None:
            return ", ".join(parts)
        parts[-1] = prov_entry.display_province

        # Bước B: Quận/Huyện (phân đoạn kế cuối)
        if len(parts) >= 2:
            dist_code, dist_entry, _ = self._match_district(parts[-2], prov_code)
            if dist_entry is not None and dist_code is not None:
                parts[-2] = self._format_district(parts[-2], dist_entry)

                # Bước C: Phường/Xã (phân đoạn thứ 3 từ cuối)
                if len(parts) >= 3:
                    parts[-3] = self._match_ward_in_segment(
                        parts[-3],
                        dist_code,
                        is_origin=is_origin,
                    )

        return ", ".join(parts)
