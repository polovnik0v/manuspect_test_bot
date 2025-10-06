import asyncio
from pathlib import Path
import uuid
from typing import Optional
from aiogram import Bot
from ..config import CFG
from faster_whisper import WhisperModel


TEMP_DIR = Path(".data/audio")
TEMP_DIR.mkdir(parents=True, exist_ok=True)

def _ffmpeg_bin() -> str:
    return CFG.FFMPEG_BIN or "ffmpeg"

async def _run_ffmpeg_to_wav(src_path: Path, dst_path: Path) -> None:
    cmd = [
        _ffmpeg_bin(), "-y",
        "-i", str(src_path),
        "-ac", "1",
        "-ar", "16000",
        "-f", "wav",
        str(dst_path),
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    _, err = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg error: {err.decode(errors='ignore')}")

async def transcribe_voice(bot: Bot, file_id: str) -> str:
    file = await bot.get_file(file_id)
    ogg_path = TEMP_DIR / f"{uuid.uuid4().hex}.ogg"
    wav_path = TEMP_DIR / f"{ogg_path.stem}.wav"
    await bot.download_file(file.file_path, destination=ogg_path)

    await _run_ffmpeg_to_wav(ogg_path, wav_path)

    if WhisperModel is None:
        return ""

    model = WhisperModel("small", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(str(wav_path), language="ru", beam_size=5)
    text = " ".join(seg.text.strip() for seg in segments if seg.text.strip())

    ogg_path.unlink(missing_ok=True)
    wav_path.unlink(missing_ok=True)

    return text.strip()

async def transcribe_file(path: Path) -> str:
    """
    Универсальная транскрипция аудио-файла с диска.
    Конвертирует в WAV 16kHz mono (если нужно) и прогоняет faster-whisper.
    """
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except Exception:
        return ""

    src = Path(path)
    work = TEMP_DIR / f"{uuid.uuid4().hex}"
    work_ogg = work.with_suffix(".ogg")
    work_wav = work.with_suffix(".wav")

    # если уже wav 16k mono — конвертация не нужна; но безопасно приведём форматом всегда
    # скопируем в .ogg, чтобы не портить исходник
    if src.suffix.lower() in {".ogg", ".oga", ".opus"}:
        work_ogg = src
    else:
        work_ogg.write_bytes(src.read_bytes())

    await _run_ffmpeg_to_wav(work_ogg, work_wav)

    model = WhisperModel("base", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(str(work_wav), language="ru", beam_size=5)
    text = " ".join(seg.text.strip() for seg in segments if seg.text.strip())

    for p in (work_ogg, work_wav):
        try:
            if p != src:
                p.unlink(missing_ok=True)
        except Exception:
            pass

    return text.strip()
