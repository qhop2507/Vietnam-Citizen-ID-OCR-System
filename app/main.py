import uuid
from pathlib import Path

import cv2
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool

from app.config import (
    ALLOWED_EXTENSIONS,
    API_DESCRIPTION,
    API_TITLE,
    API_VERSION,
    CARD_DIR,
    CARD_SEG_MODEL,
    DEVICE,
    FACE_DIR,
    FIELD_CONF,
    FIELD_DIR,
    FIELD_MODEL,
    MAX_UPLOAD_SIZE,
    OCR_MODEL,
    OUTPUT_DIR,
    SEG_CONF,
    STATIC_DIR,
    TEMPLATE_DIR,
    UPLOAD_DIR,
)
from app.schemas import ErrorResponse, HealthResponse, OCRResponse
from app.services.field_detector import FieldDetector
from app.services.ocr import VietOCRService
from app.services.perspective import PerspectiveTransform
from app.services.postprocess import PostProcessor
from app.services.qr import QRService
from app.services.segmentation import CardSegmentation

# ======================================================
# FastAPI
# ======================================================

app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
)

# ======================================================
# Static
# ======================================================

app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static",
)

app.mount(
    "/output",
    StaticFiles(directory=OUTPUT_DIR),
    name="output",
)

templates = Jinja2Templates(directory=TEMPLATE_DIR)

# ======================================================
# Load model (chỉ load 1 lần)
# ======================================================

segmentor = CardSegmentation(
    model_path=CARD_SEG_MODEL,
    conf=SEG_CONF,
)

field_detector = FieldDetector(
    model_path=FIELD_MODEL,
    conf=FIELD_CONF,
)

ocr = VietOCRService(
    model_path=OCR_MODEL,
    device=DEVICE,
)

qr = QRService()

post = PostProcessor()


# ======================================================
# Pipeline helper
# ======================================================

def _run_ocr_pipeline(image_path: Path, req_id: str) -> dict:
    seg_result = segmentor.segment(image_path)
    src_w = PerspectiveTransform.estimate_source_width(seg_result["polygon"])

    card = PerspectiveTransform.transform(
        seg_result["image"],
        seg_result["polygon"],
    )

    det = field_detector.detect_detailed(card)
    if det["bottom_clipped"]:
        card = PerspectiveTransform.transform(
            seg_result["image"],
            seg_result["polygon"],
            extra_bottom=0.10,
        )
        det = field_detector.detect_detailed(card)

    card = det["card"]
    fields = det["fields"]

    card_path = CARD_DIR / f"{req_id}.jpg"
    cv2.imwrite(
        str(card_path),
        card,
        [cv2.IMWRITE_JPEG_QUALITY, 100],
    )

    field_detector.save(fields, FIELD_DIR / req_id)

    face_path = None
    if "face" in fields and len(fields["face"]) > 0:
        face_path = FACE_DIR / f"{req_id}.jpg"
        cv2.imwrite(
            str(face_path),
            fields["face"][0],
            [cv2.IMWRITE_JPEG_QUALITY, 100],
        )

    raw_ocr, confs = ocr.predict_fields_with_conf(fields)
    qr_text = qr.decode_fields(fields, card_image=card)
    qr_parsed = qr.parse_cccd_qr(qr_text)
    raw_ocr["qr"] = qr_text

    result = post.process(
        raw_ocr,
        qr_data=qr_parsed,
        confs=confs,
        src_card_width=src_w,
    )

    return {
        "success": True,
        "card_image": f"/output/card/{req_id}.jpg",
        "face_image": f"/output/face/{req_id}.jpg" if face_path else "",
        "data": result,
    }


# ======================================================
# Home
# ======================================================

@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
    )


# ======================================================
# Health
# ======================================================

@app.get("/health", response_model=HealthResponse)
def health():
    return {"status": "ok"}


# ======================================================
# OCR
# ======================================================

@app.post(
    "/ocr",
    response_model=OCRResponse,
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
async def detect_cccd(
    image: UploadFile = File(...)
):
    filename = image.filename or "upload.jpg"
    suffix = Path(filename).suffix.lower()

    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Định dạng ảnh không được hỗ trợ.",
        )

    content = await image.read()
    if len(content) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Dung lượng ảnh vượt quá giới hạn cho phép (20MB).",
        )

    req_id = uuid.uuid4().hex
    image_path = UPLOAD_DIR / f"{req_id}{suffix}"

    try:
        with open(image_path, "wb") as f:
            f.write(content)

        payload = await run_in_threadpool(_run_ocr_pipeline, image_path, req_id)
        return JSONResponse(status_code=200, content=payload)

    except (RuntimeError, ValueError) as e:
        raise HTTPException(
            status_code=422,
            detail=str(e),
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )
    finally:
        try:
            if image_path.exists():
                image_path.unlink()
        except OSError:
            pass
