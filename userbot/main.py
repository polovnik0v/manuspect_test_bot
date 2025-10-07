import logging, time
from pyrogram import Client, filters
from pyrogram.types import Message
from pyrogram.enums import ChatType
from pathlib import Path
from bot.app.llm.prompts import IMAGE_PROMPT_PREFIX, AUDIO_PROMPT_PREFIX
# from bot.app.media.image import ocr_image

from bot.app.config import CFG
from bot.app.insights import save_insights_from_text
from bot.app.llm.graph import generate_answer_from_plaintext
from bot.app.llm.vlm import describe_image_with_vlm
from bot.app.media.audio import transcribe_file

import json
from pyrogram import filters
from pyrogram.types import Message
from bot.app.integrations.manuspect import get_element

# from bot.app.net.http_client import HostNotAllowed

logging.basicConfig(level=getattr(logging, CFG.LOG_LEVEL.upper(), logging.INFO),
                    format="%(asctime)s %(levelname)s %(name)s — %(message)s")

if not CFG.TG_API_ID or not CFG.TG_API_HASH:
    raise RuntimeError("Set TG_API_ID / TG_API_HASH in .env")

app = Client("userbot", api_id=int(CFG.TG_API_ID), api_hash=CFG.TG_API_HASH, workdir=".")


# @app.on_message(filters.private & filters.text) 
# async def on_text(_, m):
#     try:
#         # сохраняем инсайт из текста
#         save_insights_from_text(str(m.chat.id), m.text or "")
#         ans = await generate_answer_from_plaintext(str(m.chat.id), m.text or "")
#         await m.reply_text(ans)
        
#     except Exception:
#         logging.exception("on_text failed")
#         await m.reply_text("Не смог ответить сейчас.")

@app.on_message(filters.text & filters.private)
async def on_text(client, m: Message):
    text = (m.text or "").strip().lower()

    if text in ("за работу", "работать", "в бой"):
        await m.reply_text("запрос к Manuspect API...", quote=True)
        res = await get_element(1)
        if "body" in res:
            # если слишком длинный, обрежем
            if len(body) > 1500:
                body = body[:1500] + "…"
            await m.reply_text(f"Ответ от API:\n```\n{body}\n```", quote=True)
        else:
            await m.reply_text(f"Ошибка: {res}", quote=True)
        return

    ans = await generate_answer_from_plaintext(str(m.chat.id), m.text or "")
    await m.reply_text(ans)


TRIGGER_PREFIX = "!"  # префикс
@app.on_message(filters.group & filters.text)
async def on_group(_, m):
    txt = (m.text or "").strip()
    mentioned = bool(getattr(m, "mentioned", False))
    has_prefix = TRIGGER_PREFIX and txt.startswith(TRIGGER_PREFIX)
    if not (mentioned or has_prefix):
        return
    if has_prefix:
        txt = txt[len(TRIGGER_PREFIX):].strip()
     # сохраняем инсайт из группового текста
    save_insights_from_text(str(m.chat.id), txt)
    ans = await generate_answer_from_plaintext(str(m.chat.id), txt)
    await m.reply_text(ans, quote=True)

REPLY_ON_MENTION = True     # если упомянули
IMAGES_DIR = Path(".data/userbot_images")
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

def _is_image_document(msg: Message) -> bool:
    return bool(msg.document and (msg.document.mime_type or "").startswith("image/"))

#  ЛИЧКА фото
@app.on_message(filters.incoming & filters.private & (filters.photo | filters.document))
async def on_image_private(client: Client, msg: Message):
    # отфильтровать документы не-изображения
    if msg.document and not _is_image_document(msg):
        return

    caption = (msg.caption or "").strip()

    try:
        file_path = await msg.download(file_name=str(IMAGES_DIR))
        img_path = Path(file_path)

        # промпт к VLM
        question = (
            "Проанализируй изображение. Если там есть текст — процитируй его. "
            "Дай краткий ответ по сути вопроса пользователя (если он есть в подписи). "
        )
        if caption:
            question += f"\nВопрос/контекст от пользователя: {caption}"

        vlm_answer = describe_image_with_vlm(img_path, question)
        # инсайты из текста ответа
        save_insights_from_text(str(msg.chat.id), vlm_answer)
        save_insights_from_text(str(msg.chat.id), caption or "")

        final = vlm_answer

        await msg.reply_text(final, quote=True)

    except Exception:
        logging.exception("userbot image handler (private) failed")
        await msg.reply_text("Не смог обработать изображение.", quote=True)

# ГРУППЫ: фото
@app.on_message(
    filters.incoming
    & filters.group
    & (filters.photo | filters.document)
    & (filters.mentioned | filters.text | filters.caption)  # чтобы мог читать префикс
)
async def on_image_group(client: Client, msg: Message):
    if msg.document and not _is_image_document(msg):
        return

    caption = (msg.caption or "").strip()

    # логика триггера: либо префикс, либо упоминание
    has_prefix = bool(TRIGGER_PREFIX and caption.startswith(TRIGGER_PREFIX))
    if has_prefix:
        caption = caption[len(TRIGGER_PREFIX):].strip()
    elif REPLY_ON_MENTION:
        if not msg.mentioned:
            return
    else:
        return

    try:
        file_path = await msg.download(file_name=str(IMAGES_DIR))
        img_path = Path(file_path)

        # промпт к VLM
        question = (
            "Проанализируй изображение. Если там есть текст — процитируй его. "
            "Дай краткий ответ по сути вопроса пользователя (если он есть в подписи). "
        )
        if caption:
            question += f"\nВопрос/контекст от пользователя: {caption}"

        vlm_answer = describe_image_with_vlm(img_path, question)
        # сохраняем инсайты из текста ответа
        save_insights_from_text(str(msg.chat.id), vlm_answer)
        save_insights_from_text(str(msg.chat.id), caption or "")

        final = vlm_answer

        await msg.reply_text(final, quote=True)
    except Exception:
        logging.exception("userbot image handler (group) failed")
        await msg.reply_text("Не смог обработать изображение.", quote=True)

AUDIO_DIR = Path(".data/userbot_audio")
AUDIO_DIR = Path(".data/userbot_audio")
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
MIN_REPLY_INTERVAL_SEC = 4
_last_reply_ts: dict[int, float] = {}

def _rate_limited(chat_id: int) -> bool:
    now = time.time()
    t = _last_reply_ts.get(chat_id, 0.0)
    if now - t < MIN_REPLY_INTERVAL_SEC:
        return True
    _last_reply_ts[chat_id] = now
    return False

# ЛИЧКА
@app.on_message(
    filters.incoming & filters.private & (
        filters.voice | filters.audio | (filters.document)
    )
)
async def on_audio_private(client: Client, msg: Message):
    # документы, которые не audio/* — игнор
    if msg.document and not (msg.document.mime_type or "").startswith("audio/"):
        return
    if _rate_limited(msg.chat.id):
        return

    try:
        path = await msg.download(file_name=str(AUDIO_DIR))
        transcript = await transcribe_file(Path(path))
        if not transcript:
            await msg.reply_text("Не удалось распознать речь. Проверь FFmpeg/Whisper.", quote=True)
            return
        # инсайты: из транскрипта
        save_insights_from_text(str(msg.chat.id), transcript)
        prompt = AUDIO_PROMPT_PREFIX.format(transcript=transcript)
        answer = await generate_answer_from_plaintext(str(msg.chat.id), prompt)
        await msg.reply_text(answer, quote=True)
    except Exception:
        import logging
        logging.exception("userbot audio handler (private) failed")
        await msg.reply_text("Не смог обработать аудио.", quote=True)

# ГРУППЫ
@app.on_message(
    filters.incoming
    & filters.group
    & (filters.voice | filters.audio | filters.document)
)
async def on_audio_group(client: Client, msg: Message):
    if msg.document and not (msg.document.mime_type or "").startswith("audio/"):
        return
    if _rate_limited(msg.chat.id):
        return

    # триггеры: префикс в подписи/тексте или упоминание
    text_like = (msg.caption or msg.text or "").strip()
    has_prefix = bool(TRIGGER_PREFIX and text_like.startswith(TRIGGER_PREFIX))
    if has_prefix:
        text_like = text_like[len(TRIGGER_PREFIX):].strip()
    elif REPLY_ON_MENTION:
        if not getattr(msg, "mentioned", False):
            return
    else:
        return

    try:
        path = await msg.download(file_name=str(AUDIO_DIR))
        transcript = await transcribe_file(Path(path))
        if not transcript:
            await msg.reply_text("Не удалось распознать речь. Проверь FFmpeg/Whisper.", quote=True)
            return
        
        save_insights_from_text(str(msg.chat.id), transcript or "")
        prompt = AUDIO_PROMPT_PREFIX.format(transcript=transcript)
        answer = await generate_answer_from_plaintext(str(msg.chat.id), prompt)
        await msg.reply_text(answer, quote=True)
    except Exception:
        import logging
        logging.exception("userbot audio handler (group) failed")
        await msg.reply_text("Не смог обработать аудио.", quote=True)

# @app.on_message(filters.private & filters.text & filters.regex(r"^!manu_task\s+(.+)$"))
# async def cmd_manu_task(_, m: Message):
#     """
#     Пример:
#     !manu_task {"title":"Сверстать бриф","description":"сделать до пятницы","priority":"high"}
#     """
#     try:
#         body_str = m.matches[0].group(1).strip()
#         payload = json.loads(body_str)
#     except Exception:
#         await m.reply_text("Нужно передать валидный JSON: `!manu_task { ... }`", quote=True)
#         return

#     try:
#         res = await manuspect_post_task(payload)
#         # Красиво покажем кусок ответа
#         pretty = json.dumps(res.get("data"), ensure_ascii=False, indent=2)
#         if len(pretty) > 1500:
#             pretty = pretty[:1500] + "…"
#         await m.reply_text(f"✅ Отправил в Manuspect\n```json\n{pretty}\n```", quote=True)
#     except HostNotAllowed:
#         await m.reply_text("⛔ manuspect.ru не в HTTP_ALLOWED_HOSTS. Добавь и перезапусти.", quote=True)
#     except Exception as e:
#         await m.reply_text(f"❌ Ошибка вызова: {e}", quote=True)

app.run()
