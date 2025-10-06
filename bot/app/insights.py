# bot/app/insights_llm.py
from __future__ import annotations
from pathlib import Path
from typing import List, Dict
import hashlib, json, os, time, logging

from .config import CFG

log = logging.getLogger("insights")

INSIGHTS_DIR = Path(".data/insights").resolve()
INSIGHTS_DIR.mkdir(parents=True, exist_ok=True)

# троттлинг (чтоб не бомбить API): не чаще 3 сек на чат
_COOLDOWN_SEC = 3
_last_call: Dict[str, float] = {}

def _line_hash(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]

def _save(chat_id: str, insights: List[str]) -> int:
    if not insights:
        return 0
    txt = INSIGHTS_DIR / f"{chat_id}.txt"
    idx = INSIGHTS_DIR / f"{chat_id}.idx"

    known = set()
    if idx.exists():
        known = {x.strip() for x in idx.read_text("utf-8", errors="ignore").splitlines() if x.strip()}

    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    new_lines, new_hashes = [], []
    for s in insights:
        s = s.strip()
        if not (6 <= len(s) <= 300):
            continue
        h = _line_hash(s)
        if h in known:
            continue
        new_lines.append(f"[{ts} UTC] {s}")
        new_hashes.append(h)

    if not new_lines:
        return 0

    with txt.open("a", encoding="utf-8") as f:
        for line in new_lines:
            f.write(line + os.linesep)
    with idx.open("a", encoding="utf-8") as f:
        for h in new_hashes:
            f.write(h + os.linesep)

    log.info("insights: saved %d line(s) -> %s", len(new_lines), txt)
    return len(new_lines)

def _llm_extract(text: str) -> List[str]:
    """
    LLM принимает полный текст сообщения и решает, есть ли в нём инсайт.
    Возвращает список кратких инсайтов (или пустой).
    """
    if not CFG.MISTRAL_API_KEY:
        log.debug("insights: MISTRAL_API_KEY missing — skip")
        return []

    try:
        from langchain_mistralai import ChatMistralAI
        from langchain_core.messages import SystemMessage, HumanMessage
    except Exception:
        log.exception("insights: langchain_mistralai not available")
        return []

    # экономим контекст: обрежем очень длинные реплики
    text = text.strip()
    if len(text) > 4000:
        text = text[:4000]

    llm = ChatMistralAI(
        api_key=CFG.MISTRAL_API_KEY,
        model="mistral-medium",      # можно заменить на другую модель Mistral
        temperature=0.1,
        max_tokens=256,
        model_kwargs={"response_format": {"type": "json_object"}},
    )

    system = (
        "Ты извлекаешь ИНФОРМАЦИЮ ТОЛЬКО ЕСЛИ ОНА ЯВЛЯЕТСЯ 'ИНСАЙТОМ' ДЛЯ ДАЛЬНЕЙШЕЙ ПАМЯТИ.\n"
        "Инсайт — это короткий, устойчивый и полезный для будущих разговоров факт: "
        "предпочтение, ограничение, договорённость, цель/срок, привычка, контакт/ссылка, профильный факт.\n"
        "Не сохраняй эмоции, вежливости, разовые состояния или общие фразы без пользы.\n"
        "Ответь строго JSON без преамбулы:\n"
        '{"is_insight": <true|false>, "insights": ["...","..."]}\n'
        "Каждый элемент — самостоятельная короткая фраза до 200 символов. Не придумывай лишнего."
    )

    msgs = [SystemMessage(content=system), HumanMessage(content=text)]
    try:
        resp = llm.invoke(msgs)
        raw = resp.content if isinstance(resp.content, str) else str(resp.content)
        log.debug("insights LLM raw: %r", raw)
        data = json.loads(raw)
        if not data.get("is_insight"):
            return []
        items = [str(x).strip() for x in data.get("insights", []) if str(x).strip()]
        # финальная нормализация/ограничение длины
        out = []
        seen = set()
        for s in items:
            s = s[:200]
            if s not in seen:
                out.append(s)
                seen.add(s)
        print("ИСАЙТ:", out)
        return out
    except Exception:
        log.exception("insights: LLM extract failed")
        return []

def save_insights_from_text(chat_id: str, text: str) -> int:
    """
    LLM решает, есть ли инсайт. Если есть сохраняет в TXT.
    """
    text = (text or "").strip()
    if not text:
        return 0

    # троттлинг
    now = time.time()
    last = _last_call.get(chat_id, 0.0)
    if now - last < _COOLDOWN_SEC:
        log.debug("insights: throttled for chat %s", chat_id)
        return 0
    _last_call[chat_id] = now

    insights = _llm_extract(text)
    if not insights:
        log.debug("insights: none for chat %s", chat_id)
        return 0
    return _save(chat_id, insights)

import json, re, logging
log = logging.getLogger("insights")

def _parse_json_from_raw(raw: str) -> dict | None:
    if not raw:
        return None
    s = raw.strip()

    # 1) Снять markdown-фенсы ```...```
    if s.startswith("```"):
        # Уберём первые и последние тройные апострофы
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)

    # 2) Быстрая попытка: весь текст — JSON
    try:
        return json.loads(s)
    except Exception:
        pass

    # 3) Выдёргиваем первый JSON-объект {...} внутри произвольного текста
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if m:
        candidate = m.group(0)
        try:
            return json.loads(candidate)
        except Exception:
            pass

    # 4) Иногда модели возвращают массив верхнего уровня
    m = re.search(r"\[.*\]", s, flags=re.DOTALL)
    if m:
        candidate = m.group(0)
        try:
            data = json.loads(candidate)
            return {"is_insight": bool(data), "insights": data if isinstance(data, list) else []}
        except Exception:
            pass

    log.debug("insights: cannot parse JSON from raw=%r", raw[:300])
    return None
