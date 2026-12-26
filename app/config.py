
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):

    # OpenAI API
    OPENAI_API_KEY: str = ""
    OPENAI_CHAT_MODEL: str = "gpt-4.1-mini"
    OPENAI_VISION_MODEL: str = "gpt-4.1-mini"

    # Pinecone Vector Database
    PINECONE_API_KEY: str = ""
    PINECONE_INDEX: str = "medical-agent-vector-v2"

    # Embedding Model
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"

    # Tavily Web Search
    TAVILY_API_KEY: str = ""

    # API Authentication
    API_TOKEN: str = ""

    # CORS Configuration
    ALLOWED_ORIGINS: str = "*"

    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()
