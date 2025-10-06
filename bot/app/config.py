from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    MODEL: str
    TELEGRAM_BOT_TOKEN: str
    MISTRAL_API_KEY: str | None = None
    ENV: str = "dev"
    LOG_LEVEL: str = "INFO"

    # работа с аудио и фото
    TESSERACT_CMD:  str | None = None
    TESSERACT_LANG: str = "rus+eng"
    TESSDATA_PREFIX:  str | None = None
    FFMPEG_BIN:  str | None = None

    # параметры контекста
    MODEL_CONTEXT_TOKENS: int = 65536
    MAX_OUTPUT_TOKENS: int = 512   
    HISTORY_CHAR_FALLBACK_LIMIT: int = 65536

    TG_API_ID: Optional[int] = Field(default=None, alias="TG_API_ID")
    TG_API_HASH: Optional[str] = Field(default=None, alias="TG_API_HASH")
    TG_USERBOT_SESSION: str = Field(default="userbot.session", alias="TG_USERBOT_SESSION")

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


CFG = Settings()
