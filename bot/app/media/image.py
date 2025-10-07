from pathlib import Path
import pytesseract
import uuid
from typing import Optional
import os
import logging

from aiogram import Bot
from PIL import Image
import numpy as np
import cv2

from ..config import CFG


if CFG.TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = CFG.TESSERACT_CMD
if getattr(CFG, "TESSDATA_PREFIX", None):
    os.environ["TESSDATA_PREFIX"] = CFG.TESSDATA_PREFIX

# EasyOCR
try:
    import easyocr  # type: ignore
    _easy_reader = None  # lazy init
except Exception:
    easyocr = None  # type: ignore
    _easy_reader = None  # type: ignore

TEMP_DIR = Path(".data/images")
TEMP_DIR.mkdir(parents=True, exist_ok=True)


async def download_image(bot: Bot, file_id: str) -> Path:
    file = await bot.get_file(file_id)
    suffix = Path(file.file_path).suffix or ".jpg"
    img_path = TEMP_DIR / f"{uuid.uuid4().hex}{suffix}"
    await bot.download_file(file.file_path, destination=img_path)
    return img_path


def _read_cv(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        with Image.open(path) as im:
            im = im.convert("RGB")
            img = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    return img


def _preprocess_for_ocr(path: Path) -> np.ndarray:
    img = _read_cv(path)

    h, w = img.shape[:2]
    if w < 1600:
        scale = 1600 / w
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # фильтрация шума + добавление резкости
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    sharp = cv2.addWeighted(gray, 1.5, blur, -0.5, 0)

    _, th = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # морфология для разлипления
    kernel = np.ones((2, 2), np.uint8)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)

    return th


def _ocr_tesseract(img_or_path: Path | np.ndarray, lang: str) -> str:
    if pytesseract is None:
        return ""
    try:
        if isinstance(img_or_path, Path):
            text = pytesseract.image_to_string(Image.open(img_or_path), lang=lang)
            return (text or "").strip()
        else:
            # перебор режимов
            tries = [
                {"oem": 3, "psm": 6},
                {"oem": 3, "psm": 7},
                {"oem": 1, "psm": 11},
            ]
            for t in tries:
                cfg = f'--oem {t["oem"]} --psm {t["psm"]}'
                txt = pytesseract.image_to_string(img_or_path, lang=lang, config=cfg) or ""
                txt = txt.strip()
                if txt:
                    return txt
            return ""
    except Exception as e:
        logging.exception("Tesseract OCR failed")
        return ""


def _ocr_easyocr(path: Path, languages: list[str]) -> str:
    if easyocr is None:
        return ""
    global _easy_reader
    try:
        if _easy_reader is None:
            _easy_reader = easyocr.Reader(languages, gpu=False)
        result = _easy_reader.readtext(str(path), detail=0, paragraph=True)
        text = "\n".join([r.strip() for r in result if r and r.strip()])
        return text.strip()
    except Exception:
        logging.exception("EasyOCR failed")
        return ""
