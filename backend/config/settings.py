"""
Configuration Settings
"""

from pydantic_settings import BaseSettings
from typing import List
import os

class Settings(BaseSettings):
    # Application
    APP_NAME: str = "UMKM Recommendation System"
    VERSION: str = "1.0.0"
    ENVIRONMENT: str = "development"
    DEBUG: bool = True
    
    # API
    API_V1_PREFIX: str = "/api"
    ALLOWED_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://localhost:8000",
    ]
    
    # Database
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "umkm_recommendation"
    POSTGRES_USER: str = "postgres"
    POSTGRES_PASSWORD: str = "password"
    
    MONGODB_URL: str = "mongodb://localhost:27017"
    MONGODB_DB: str = "umkm_data"
    
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    REDIS_TTL: int = 3600  # 1 hour
    
    # Model Settings
    MODEL_PATH: str = "./data/models"
    INDOBERT_MODEL: str = "indobenchmark/indobert-base-p1"
    MBERT_MODEL: str = "bert-base-multilingual-cased"
    
    # Training Settings
    MAX_SEQ_LENGTH: int = 128
    BATCH_SIZE: int = 16
    LEARNING_RATE: float = 2e-5
    NUM_EPOCHS: int = 5
    WARMUP_STEPS: int = 100
    WEIGHT_DECAY: float = 0.01
    
    # ABSA Settings
    ASPECTS: List[str] = ["food_quality", "service", "price"]
    SENTIMENT_LABELS: List[str] = ["positive", "neutral", "negative"]
    NUM_LABELS: int = 3
    
    # Recommendation Settings
    CONTENT_WEIGHT: float = 0.4
    COLLABORATIVE_WEIGHT: float = 0.3
    SENTIMENT_WEIGHT: float = 0.3
    TOP_K_RECOMMENDATIONS: int = 10
    
    # File Upload
    MAX_UPLOAD_SIZE: int = 10 * 1024 * 1024  # 10MB
    ALLOWED_EXTENSIONS: List[str] = [".csv", ".xlsx"]
    
    # Social Media API (untuk future implementation)
    INSTAGRAM_ACCESS_TOKEN: str = ""
    FACEBOOK_ACCESS_TOKEN: str = ""
    
    class Config:
        env_file = ".env"
        case_sensitive = True

settings = Settings()
