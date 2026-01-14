from pydantic_settings import BaseSettings
from typing import List
import json

class Settings(BaseSettings):
    """Application settings loaded from environment variables"""
    
    # AWS Configuration
    AWS_REGION: str = "us-east-1"
    AWS_ACCESS_KEY_ID: str = ""
    AWS_SECRET_ACCESS_KEY: str = ""
    
    # S3 Configuration
    S3_BUCKET_NAME: str = "cc-chatbot-processes"
    
    # Bedrock Configuration
    KNOWLEDGE_BASE_ID: str = "TOYRUHOKPI"
    DATA_SOURCE_ID: str = ""
    BEDROCK_MODEL_ARN: str = "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-sonnet-20240229-v1:0"
    
    # API Configuration
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    CORS_ORIGINS: List[str] = ["*"]
    
    # Logging
    LOG_LEVEL: str = "INFO"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Parse CORS_ORIGINS if it's a string
        if isinstance(self.CORS_ORIGINS, str):
            try:
                self.CORS_ORIGINS = json.loads(self.CORS_ORIGINS)
            except json.JSONDecodeError:
                self.CORS_ORIGINS = [self.CORS_ORIGINS]

# Create global settings instance
settings = Settings()