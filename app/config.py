from pydantic_settings import BaseSettings
from typing import List
import os

class Settings(BaseSettings):
    # Información del proyecto
    PROJECT_NAME: str = "ML Iris Classifier API"
    VERSION: str = "1.0.0"
    DESCRIPTION: str = "API FastAPI para clasificación de flores Iris con interfaz Streamlit"
    
    # Base de datos
    DATABASE_URL: str = "sqlite:///./app.db"
    # Para PostgreSQL: "postgresql://user:password@localhost/dbname"
    # Para MySQL: "mysql+pymysql://user:password@localhost/dbname"
    
    # CORS
    ALLOWED_ORIGINS: List[str] = ["*"]
    
    # ML Models - Rutas relativas al directorio raíz del proyecto
    MODEL_PATH: str = "trained_models/model_v1.pkl"
    SCALER_PATH: str = "trained_models/scaler.pkl"
    MODEL_TYPE: str = "RandomForestClassifier"
    DATASET: str = "Iris"
    
    # Configuración de entorno
    ENVIRONMENT: str = "development"
    DEBUG: bool = True
    
    # Logging
    LOG_LEVEL: str = "INFO"
    
    class Config:
        env_file = ".env"
        case_sensitive = True

settings = Settings()