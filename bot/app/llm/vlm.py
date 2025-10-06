from __future__ import annotations
from pathlib import Path
from typing import List, Dict, Any
import base64, logging, io

from bot.app.config import CFG

log = logging.getLogger("vlm")

VLM_MODEL = "pixtral-12b-2409"

def _load_and_shrink(image_path: Path, max_side: int = 1600, quality: int = 85) -> bytes:
    try:
        from PIL import Image
    except Exception:
        return image_path.read_bytes()
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = max(w, h) / float(max_side)
        if scale > 1.0:
            im = im.resize((int(w/scale), int(h/scale)))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue()

def _to_data_url_jpeg(image_bytes: bytes) -> str:
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"

def describe_image_with_vlm(image_path: Path, prompt: str) -> str:
    if not CFG.MISTRAL_API_KEY:
        return "VLM отключена: не задан MISTRAL_API_KEY."

    img_bytes = _load_and_shrink(image_path) 
    img_url = _to_data_url_jpeg(img_bytes)

    content = [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": img_url},
    ]

    try:
        from mistralai import Mistral 
        client = Mistral(api_key=CFG.MISTRAL_API_KEY)

        resp = client.chat.complete(
            model=VLM_MODEL,                         # напр. "pixtral-12b-2409"
            messages=[{"role": "user", "content": content}],
            temperature=0.2,
            max_tokens=512,
        )

        parts = getattr(resp.choices[0].message, "content", "")
        if isinstance(parts, list):
            out = ""
            for p in parts:
                t = p.get("text") if isinstance(p, dict) else getattr(p, "text", None)
                if t:
                    out += t
            return out.strip() or "Пустой ответ VLM."
        elif isinstance(parts, str):
            return parts.strip() or "Пустой ответ VLM."
        return "Пустой ответ VLM."
    except Exception:
        log.exception("VLM request failed (new sdk)")
        return "Не смог проанализировать изображение."
