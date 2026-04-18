from pydantic_settings import BaseSettings
from functools import lru_cache
from typing import Optional


class Settings(BaseSettings):
    APP_ENV: str = "development"
    APP_PORT: int = 8000
    DEBUG: bool = True

    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@db:5432/aidocs"
    DATABASE_SYNC_URL: str = "postgresql://postgres:postgres@db:5432/aidocs"

    REDIS_URL: str = "redis://redis:6379/0"
    CELERY_BROKER_URL: str = "redis://redis:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://redis:6379/1"

    # OpenAI
    OPENAI_API_KEY: str = "sk-placeholder"
    OPENAI_MODEL: str = "gpt-4o-mini"
    OPENAI_MAX_TOKENS: int = 2000
    OPENAI_TEMPERATURE: float = 0.3

    # Document processing
    MAX_FILE_SIZE_MB: int = 20
    UPLOAD_DIR: str = "/tmp/uploads"
    CHUNK_SIZE: int = 3000
    CHUNK_OVERLAP: int = 200

    SECRET_KEY: str = "change_this_secret"

    class Config:
        env_file = ".env"
        case_sensitive = True


@lru_cache()
def get_settings() -> Settings:
    return Settings()
