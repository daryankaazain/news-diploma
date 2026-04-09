from pydantic_settings import BaseSettings
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

class Settings(BaseSettings):
    # База данных
    DATABASE_URL: str = "sqlite+aiosqlite:///./data/news.db"
    # Для PostgreSQL:
    # DATABASE_URL: str = "postgresql+asyncpg://user:pass@localhost:5432/news_db"

    # ML-модель
    MODEL_PATH: str = str(BASE_DIR / "ml" / "artifacts" / "sentiment_model.pkl")
    VECTORIZER_PATH: str = str(BASE_DIR / "ml" / "artifacts" / "tfidf_vectorizer.pkl")

    # Парсер
    PARSE_INTERVAL_MINUTES: int = 15
    MAX_ARTICLES_PER_SOURCE: int = 30

    # RSS-ленты
    RSS_FEEDS: dict = {
        "ria": "https://ria.ru/export/rss2/archive/index.xml",
        "tass": "https://tass.ru/rss/v2.xml",
        "lenta": "https://lenta.ru/rss/news",
    }

    # API
    API_PREFIX: str = "/api/v1"
    CORS_ORIGINS: list = ["http://localhost:3000", "http://localhost:5173"]

    # Логирование
    LOG_LEVEL: str = "INFO"

    class Config:
        env_file = ".env"

settings = Settings()