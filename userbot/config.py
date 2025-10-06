from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    TG_API_ID: str
    TG_API_HASH: str
    TG_USERBOT_SESSION: str

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

CFG = Settings()
