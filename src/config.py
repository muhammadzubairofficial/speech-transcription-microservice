# src/config.py
from pydantic import BaseSettings, Field
from typing import Optional

class Settings(BaseSettings):
    whisper_model: str = Field("small", env="WHISPER_MODEL")
    enable_separation: bool = Field(True, env="ENABLE_SEPARATION")
    target_sr: int = Field(16000, env="TARGET_SR")
    max_file_size_mb: int = Field(50, env="MAX_FILE_SIZE_MB")
    log_level: str = Field("INFO", env="LOG_LEVEL")

    class Config:
        env_file = ".env"

settings = Settings()
