<h1 align="center">
🇻🇳 Hệ Thống Nhận Dạng & Trích Xuất Thông Tin CCCD Việt Nam
</h1>

<p align="center">
  <b>Vietnam Citizen ID OCR System</b> — Giải pháp nhận dạng và chuẩn hóa thông tin Căn cước công dân gắn chip sử dụng <b>YOLO11</b>, <b>VietOCR</b>, <b>zxing-cpp</b>, <b>OpenCV</b> và <b>FastAPI</b>.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/YOLO11-Ultralytics-8A2BE2" alt="YOLO11">
  <img src="https://img.shields.io/badge/VietOCR-Transformer-orange" alt="VietOCR">
  <img src="https://img.shields.io/badge/zxing--cpp-QR%20Decoder-2E7D32" alt="zxing-cpp">
  <img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/License-MIT-green" alt="MIT License">
</p>

<p align="center">
  <img src="assets/demo.png" width="1000" alt="Vietnam Citizen ID OCR System Demo"/>
</p>

---

## 1. Tổng quan & Bài toán thực tế

Hệ thống tự động hóa quá trình trích xuất thông tin từ ảnh chụp **Căn cước công dân (CCCD) Việt Nam**, phục vụ bài toán định danh điện tử (eKYC), nhập liệu hồ sơ hành chính, ngân hàng và kiểm tra thông tin tự động qua Web UI hoặc REST API.

Trong thực tế, ảnh CCCD do người dùng tải lên thường gặp nhiều yếu tố gây sai sót nghiêm trọng cho mô hình OCR thông thường:
- **Méo phối cảnh & xoay hướng:** ảnh chụp nghiêng góc, xoay dọc 90° hoặc lộn ngược 180°.
- **Cắt thiếu mép thẻ:** vùng phân đoạn bị hụt ở đáy thẻ làm mất dòng thứ 2 của **Nơi thường trú**.
- **Dính chữ nhãn in sẵn:** vùng cắt trường chữ lấn sang dòng nhãn (*"Quê quán / Place of origin"*, *"Nơi thường trú"*), khiến VietOCR ép chiều cao về `32px` bị nhiễu và **mất dấu tiếng Việt**.
- **Nền hoa văn trống đồng & mờ nhòe:** dễ đọc nhầm dấu `/` thành `1` trong ngày tháng (`25107/2028`), mất hoặc sai dấu ở tên địa danh (`Hoa Nam` thay vì `Hòa Nam`, `Giàng Võ` thay vì `Giảng Võ`).
- **Mã QR mật độ cao:** các trình đọc cơ bản không giải mã được QR kích thước nhỏ trên ảnh thẻ.

Project này giải quyết đồng bộ các vấn đề trên thông qua **pipeline 6 giai đoạn**, kết hợp Deep Learning, thị giác máy tính, giải mã QR đa biến thể và hậu xử lý theo **Luật Căn cước** cùng **Từ điển Hành chính Việt Nam 3 cấp**.

---

## 2. Kiến trúc hệ thống

```mermaid
flowchart TD
    A["Ảnh đầu vào (Upload)"] --> B["YOLO11n-seg: Phân đoạn vùng thẻ CCCD"]
    B --> C["Nắn phối cảnh 4 góc thật & Chuẩn hóa 1280x808"]
    C --> D["Tự xoay ngang 90 độ & Kiểm tra hướng Quốc huy 180 độ"]
    D --> E["YOLO11s: Phát hiện 13 trường thông tin"]
    E --> F{"Kiểm tra cắt lẹm mép dưới?"}
    F -- "Có" --> C2["Mở rộng biên dưới +10% & Nắn lại"] --> E
    F -- "Không" --> G["NMS + Lọc mảnh cụt + Padding bất đối xứng + trim_vertical_bleed"]

    G --> H1["Nhánh 1: Trích xuất ảnh chân dung (face)"]
    G --> H2["Nhánh 2: Giải mã QR (zxing-cpp + OpenCV, 5 biến thể + quiet zone 24px)"]
    G --> H3["Nhánh 3: VietOCR (Greedy + Beam Search cho tên & địa chỉ)"]

    H2 --> I["Tách 7 trường chuẩn từ QR Bộ Công An"]
    H3 --> J["Hậu xử lý & Chuẩn hóa dữ liệu"]
    I --> J

    J --> K["Đối chiếu 12 số CCCD + Mốc hết hạn 25/40/60 tuổi + Từ điển Tỉnh-Huyện-Xã"]
    K --> L["FastAPI JSON Response & Giao diện Web Bootstrap 5"]
```

---

## 3. Các giải pháp kỹ thuật & Tối ưu độ chính xác

### 3.1. Nắn phẳng phối cảnh 4 góc thật & Tự định hướng 90°/180° ([`perspective.py`](app/services/perspective.py))
- **Trích xuất 4 đỉnh thật:** Dùng `cv2.convexHull` kết hợp `cv2.approxPolyDP` (và fallback fit 4 đường thẳng biên qua `cv2.fitLine`) để lấy đúng 4 góc của thẻ thay vì `minAreaRect`, khắc phục triệt để méo phối cảnh khi chụp xiên góc.
- **Sắp xếp tuần hoàn & chống lật gương:** Sắp xếp 4 điểm theo chiều kim đồng hồ và kiểm tra tỉ lệ cạnh dài/ngắn; nếu thẻ bị xoay dọc 90° (`h > w * 1.05`), tự động dịch vòng 1 đỉnh để đưa thẻ về chiều ngang chuẩn.
- **Định hướng 180°:** Kiểm tra mật độ vùng màu đỏ/vàng của **Quốc huy** (góc trên-trái) trong không gian màu HSV và kiểm tra dự phòng vị trí `face`/`qr` ở bước phát hiện trường.
- **Chuẩn hóa kích thước:** Toàn bộ thẻ sau nắn được đưa về **`1280 × 808 px`** (tỉ lệ chuẩn ISO/IEC 7810 ID-1 `85.60 × 53.98 mm`).

### 3.2. Tự động phát hiện & khôi phục mép dưới bị cắt thiếu ([`field_detector.py`](app/services/field_detector.py), [`main.py`](app/main.py))
- Hàm `is_bottom_clipped()` kiểm tra tương quan biên dưới của `face`, `expire_date` và các dòng `current_place` sát đáy thẻ (`y2 >= h - 4`).
- Khi phát hiện dấu hiệu hụt đáy, hệ thống tự động nắn lại thẻ từ ảnh gốc với biên dưới mở rộng thêm **`+10%`** (`extra_bottom=0.10`), giúp giữ nguyên vẹn dòng thứ 2 của nơi thường trú.

### 3.3. Padding bất đối xứng & Cắt rìa dòng nhãn `trim_vertical_bleed` ([`field_detector.py`](app/services/field_detector.py))
- **Padding bất đối xứng:** Mở rộng chiều ngang **`0.28 × chiều cao box`** để không cắt mất dấu mũ/móc ở ký tự đầu và cuối dòng; giữ chiều dọc sát biên chữ (`0.04 × chiều cao`) để tránh lấy nhầm dòng nhãn bên trên/dưới.
- **Tách dòng bằng chiếu ngang mật độ mực đen (`trim_vertical_bleed`):** Tính mật độ điểm ảnh tối theo từng hàng pixel để phát hiện "thung lũng trắng" phân cách giữa dòng nhãn nhỏ ở mép trên/dưới với dòng chữ chính, loại bỏ phần nhãn bị lọt vào box trước khi đưa sang VietOCR.
- **Khử trùng lặp & sắp xếp thứ tự đọc:** Áp dụng NMS theo từng class (`IoU > 0.50`), chỉ giữ 1 box có `conf` cao nhất cho các trường đơn dòng, gom cụm theo hàng từ trên xuống dưới / trái sang phải cho địa chỉ nhiều dòng, và loại bỏ mảnh cắt cụt sát mép ảnh.

### 3.4. Giải mã QR mật độ cao & Hợp nhất dữ liệu QR – OCR ([`qr.py`](app/services/qr.py))
- Kết hợp **`zxing-cpp`** (`LocalAverage` & `GlobalHistogram`) và **`OpenCV QRCodeDetector`** trên vùng cắt QR được mở rộng **`+16%`** kèm viền trắng **`24px` (quiet zone)**.
- Thử lần lượt 5 biến thể tiền xử lý: ảnh xám gốc, phóng đại `2x` + làm nét (unsharp mask), CLAHE, Adaptive Gaussian Threshold và Otsu Threshold; có fallback quét góc trên-phải thẻ nếu box QR bị thiếu.
- Tự động phân tích chuỗi phân cách `|` của mã QR CCCD (`Số CCCD | CMND cũ | Họ tên | Ngày sinh | Giới tính | Nơi thường trú | Ngày cấp`) để cung cấp thông tin gốc **chính xác tuyệt đối cả dấu tiếng Việt**.

### 3.5. Nhận dạng chữ kết hợp Greedy + Beam Search & Cổng chất lượng ([`ocr.py`](app/services/ocr.py), [`postprocess.py`](app/services/postprocess.py))
- Bỏ qua các vùng không chứa chữ (`face`, `qr`, `finger_print`, `features`), tránh sinh key rác và tiết kiệm thời gian suy luận.
- Giữ nguyên ảnh màu gốc (chỉ phóng đại lên `36px` nếu chiều cao `< 32px`), không nhị phân hóa hay kéo tương phản mạnh để tránh biến hoa văn trống đồng thành dấu giả.
- Dùng cơ chế an toàn luồng (`threading.Lock`) chạy **Greedy** (lấy xác suất `prob`) kết hợp **Beam Search** (`beamsearch=True`) cho `name`, `origin_place`, `current_place` và các trường có `0.45 <= prob < 0.93`.
- Với ảnh đầu vào độ phân giải quá thấp (chiều rộng thẻ gốc `< 240px` và không có QR), áp dụng ngưỡng kiểm soát `conf >= 0.78` và kiểm tra định dạng để chặn chữ bịa.

### 3.6. Hậu xử lý theo Luật Căn cước & Từ điển Hành chính Việt Nam 3 cấp ([`vn_admin.py`](app/services/vn_admin.py), [`postprocess.py`](app/services/postprocess.py))
- **Kiểm tra cấu trúc 12 số CCCD (`PPP-C-YY-XXXXXX`):** Kiểm tra 3 số đầu thuộc `001–096`, đối chiếu mã thế kỷ/giới tính ở chữ số thứ 4 và 2 số cuối năm sinh ở chữ số 5–6 để kiểm tra chéo với `gender` và `dob`.
- **Phục hồi ngày tháng & quy luật 25 / 40 / 60 tuổi:** Sửa các lỗi `/` bị nhận nhầm thành `1`, `7`, `I`, `l`, `|` (`25107/2028` → `25/07/2028`, `02/1012035` → `02/10/2035`, `20101978` → `20/10/1978`), kiểm tra lịch hợp lệ và đối chiếu ngày hết hạn theo mốc 25, 40, 60 tuổi.
- **Khớp mờ phân cấp 63 Tỉnh/Thành – Quận/Huyện – Phường/Xã:** Dữ liệu từ `vietnam-provinces==0.6.0` kết hợp `rapidfuzz` dùng hàm điểm kép (`0.65 × NFC có dấu + 0.35 × ASCII không dấu`), tự động chuẩn hóa kiểu dấu thanh mới (`Hòa`, `Thủy`), sửa lỗi sai dấu ở địa danh từ phải sang trái (`Tỉnh → Huyện → Xã`) nhưng vẫn bảo toàn nguyên vẹn số nhà, tên đường, thôn, ấp ở đầu dòng (ví dụ: *"Ấp 1, Bình Xuân, Thị xã Gò Công, Tiền Giang"*).

---

## 4. Thực nghiệm & Đánh giá (Benchmark)

### 4.1. Thông số các mô hình sử dụng

| Thành phần | Mô hình | File trọng số | Kích thước | Vai trò |
|---|---|---|---|---|
| Phân đoạn thẻ | YOLO11n-seg | `app/models/card_seg.pt` | ~5.8 MB | Tách vùng thẻ CCCD khỏi nền |
| Phát hiện trường | YOLO11s | `app/models/field_detector.pt` | ~18.4 MB | Định vị 13 vùng thông tin trên thẻ |
| Nhận dạng chữ | VietOCR (`vgg_transformer`) | `app/models/vgg_transformer.pth` | ~144.8 MB | Đọc văn bản tiếng Việt có dấu |

### 4.2. Kết quả đối chiếu Trước vs. Sau tối ưu (24 test case)

Bộ kiểm thử gồm 9 ảnh CCCD thực tế, 6 ảnh từ tập test phân đoạn và 9 kịch bản biến dạng tổng hợp (xoay 90°, lộn ngược 180°, nghiêng 15°, méo phối cảnh, giảm độ phân giải ×0.25, làm mờ Gaussian, thiếu sáng, nén JPEG q10, lóa sáng):

| Tiêu chí đánh giá | Trước tối ưu | Sau tối ưu |
|---|---|---|
| Giải mã thành công mã QR | **0 / 24** | **10 / 24** *(ảnh gốc nét + toàn bộ 8 biến thể)* |
| Thẻ xoay dọc 90° (`syn_rotate_90`) | **0 / 8 trường** | **8 / 8 trường + QR + Ngày cấp** |
| Thẻ lộn ngược 180° (`syn_rotate_180`) | **0 / 8 trường** | **8 / 8 trường + QR + Ngày cấp** |
| Khôi phục dòng 2 địa chỉ bị hụt đáy | Mất dòng dưới | **Khôi phục đầy đủ** |
| Chặn chữ rác trên ảnh thumbnail nhỏ (`< 240px`) | Trả chuỗi bịa | **Lọc sạch nhiễu, giữ đúng trường hợp lệ** |
| Key rác (`"face": "9"`) trong JSON | Xuất hiện ở mọi case | **0 / 24** *(đã loại bỏ hoàn toàn)* |
| Định dạng ngày hết hạn chuẩn `dd/mm/yyyy` | Hay sai `/` (`25107/2028`) | **19 / 19** ảnh đọc được ngày chuẩn xác |

**Ví dụ cải thiện thực tế:**
- Ngày hết hạn: `25107/2028` → **`25/07/2028`** · `02/1012035` → **`02/10/2035`** · `17108/2038` → **`17/08/2036`** *(theo mốc 40 tuổi)*
- Họ tên & Địa chỉ:
  - `PHAM DUY LONG` → **`PHẠM DUY LONG`**
  - `Hoa Nam, Ứng Hòa, Hà Nội` → **`Hòa Nam, Ứng Hòa, Hà Nội`**
  - `Số 40 Ngõ 678 Đường La Thành, Giàng Võ, Ba Đình, Hà Nội` → **`Số 40 Ngõ 678 Đường La Thành, Giảng Võ, Ba Đình, Hà Nội`**
  - `Khu Tràng Vụ Trà Cố, Thành phố móng cá, quống Ninh` → **`Khu Tràng Vỹ, Trà Cổ, Thành phố Móng Cái, Quảng Ninh`**
  - `Apic Phước Thái, Long Thanh, Đồng Nam` → **`Phước Thái, Long Thành, Đồng Nai`**
  - `Áp 1 Bình Xuân, Thị xã Gò Công, Tiền Giáng` → **`Ấp 1, Bình Xuân, Thị xã Gò Công, Tiền Giang`**

---

## 5. Cấu trúc thư mục

```text
Ocr_cccd
├── app
│   ├── __init__.py
│   ├── config.py                  # Cấu hình đường dẫn, ngưỡng conf, kích thước chuẩn 1280x808
│   ├── main.py                    # FastAPI app, xử lý upload UUID, threadpool & pipeline chính
│   ├── schemas.py                 # Pydantic schemas cho Swagger / OpenAPI
│   ├── models                     # Trọng số mô hình pretrained (Git LFS)
│   │   ├── card_seg.pt
│   │   ├── field_detector.pt
│   │   └── vgg_transformer.pth
│   ├── services
│   │   ├── __init__.py
│   │   ├── segmentation.py        # YOLO11n-seg phát hiện polygon thẻ
│   │   ├── perspective.py         # Nắn 4 góc thật, chuẩn hóa 1280x808, tự xoay 90°/180°
│   │   ├── field_detector.py      # YOLO11s detect trường, NMS, padding & trim_vertical_bleed
│   │   ├── ocr.py                 # VietOCR (Greedy + Beam Search, an toàn đa luồng)
│   │   ├── qr.py                  # Giải mã QR (zxing-cpp + OpenCV) & tách 7 trường QR CCCD
│   │   ├── vn_admin.py            # Đối chiếu & sửa dấu từ điển Hành chính VN 3 cấp
│   │   └── postprocess.py         # Hậu xử lý, kiểm tra chéo luật CCCD & hợp nhất QR
│   ├── static
│   │   ├── css/style.css
│   │   ├── images/                # Ảnh placeholder no-image.png, no-face.png
│   │   └── js/main.js             # Giao diện gọi POST /ocr và hiển thị kết quả
│   └── templates
│       └── index.html             # Giao diện Web Bootstrap 5
├── assets
│   └── demo.png                   # Ảnh minh họa giao diện hệ thống
├── Dockerfile                     # Đóng gói container chạy FastAPI
├── .dockerignore
├── .gitignore
├── .gitattributes                 # Cấu hình Git LFS cho *.pth
├── LICENSE                        # Giấy phép MIT
├── requirements.txt               # Danh sách thư viện phụ thuộc
├── run.py                         # Điểm khởi chạy Uvicorn
└── README.md
```

---

## 6. Hướng dẫn cài đặt & Triển khai

### Cách 1: Cài đặt trực tiếp bằng Python

**Yêu cầu:** Python `3.10+`, đã cài `git` và `git-lfs` để tải đầy đủ file trọng số model.

```bash
# 1. Clone repository và tải file trọng số Git LFS
git clone https://github.com/qhop2507/Vietnam-Citizen-ID-OCR-System.git
cd Vietnam-Citizen-ID-OCR-System
git lfs pull

# 2. Tạo và kích hoạt môi trường ảo
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

# 3. Cài đặt các thư viện phụ thuộc
pip install -r requirements.txt

# 4. Khởi chạy hệ thống
python run.py
```

Có thể tùy biến biến môi trường khi chạy: `HOST=0.0.0.0 PORT=8000 RELOAD=false python run.py`.

Sau khi khởi động thành công, truy cập:
- **Giao diện Web:** `http://127.0.0.1:8000`
- **Tài liệu API (Swagger UI):** `http://127.0.0.1:8000/docs`

### Cách 2: Chạy bằng Docker

```bash
docker build -t vietnam-cccd-ocr .
docker run -d -p 8000:8000 --name cccd-ocr vietnam-cccd-ocr
```

---

## 7. Tài liệu REST API

### `GET /health`
Kiểm tra trạng thái hoạt động của dịch vụ.
```json
{ "status": "ok" }
```

### `POST /ocr`
Nhận diện và trích xuất thông tin từ ảnh CCCD (`multipart/form-data`, trường `image`). Giới hạn dung lượng mặc định: **20 MB**. Hỗ trợ `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`.

**Ví dụ gọi bằng `curl`:**
```bash
curl -X POST "http://127.0.0.1:8000/ocr" \
  -F "image=@path/to/cccd.jpg"
```

**Ví dụ gọi bằng Python (`requests`):**
```python
import requests

with open("cccd.jpg", "rb") as f:
    res = requests.post("http://127.0.0.1:8000/ocr", files={"image": f})

print(res.status_code, res.json())
```

**Phản hồi thành công (`200 OK`):**
```json
{
  "success": true,
  "card_image": "/output/card/4b9d9f3a9d8c4a0f8c9a12b34c56d78e.jpg",
  "face_image": "/output/face/4b9d9f3a9d8c4a0f8c9a12b34c56d78e.jpg",
  "data": {
    "id": "082084002781",
    "name": "NGUYỄN TRỌNG NHÂN",
    "dob": "06/07/1984",
    "gender": "Nam",
    "nationality": "Việt Nam",
    "origin_place": "Bình Xuân, Thị xã Gò Công, Tiền Giang",
    "current_place": "Ấp 1, Bình Xuân, Thị xã Gò Công, Tiền Giang",
    "expire_date": "06/07/2024",
    "issue_date": "",
    "qr": ""
  }
}
```

**Bảng mã lỗi HTTP:**

| Mã HTTP | Ý nghĩa |
|---|---|
| `200 OK` | Trích xuất thông tin thành công |
| `400 Bad Request` | Định dạng tệp ảnh không được hỗ trợ |
| `413 Payload Too Large` | Dung lượng ảnh vượt quá 20 MB |
| `422 Unprocessable Entity` | Không phát hiện được thẻ CCCD hợp lệ trong ảnh |
| `500 Internal Server Error` | Lỗi xử lý nội bộ trên server |

---

## 8. Hướng phát triển

- Chia lại bộ dữ liệu `field_dataset` theo nhóm ảnh gốc (group split) để chống rò rỉ giữa `train`/`valid` và huấn luyện lại `field_detector.pt` với `fliplr=0.0`, `erasing=0.0`, `imgsz=960`.
- Fine-tune trọng số **VietOCR** trên tập ảnh dòng chữ thực tế cắt từ CCCD để nâng cao độ chính xác với ảnh mờ không có mã QR.
- Hỗ trợ xuất mô hình sang **ONNX / TensorRT** để giảm độ trễ suy luận trên CPU/GPU.
- Mở rộng trích xuất mặt sau CCCD và hỗ trợ mẫu thẻ **Căn cước 2024**.

---

<p align="center">
  Phát hành theo giấy phép <a href="LICENSE">MIT License</a>. Nếu project hữu ích, hãy tặng 1 ⭐ cho repository!
</p>
