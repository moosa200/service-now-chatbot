from pydantic_settings import BaseSettings
from typing import List, ClassVar
import json

class Settings(BaseSettings):
    # AWS Configuration
    AWS_REGION: str = "us-east-1"
    AWS_ACCESS_KEY_ID: str = ""
    AWS_SECRET_ACCESS_KEY: str = ""

    # S3 Configuration
    S3_BUCKET_NAME: str = "cc-chatbot-processes"

    # Bedrock Configuration
    KNOWLEDGE_BASE_ID: str = "JRTREWC4MJ"
    DATA_SOURCE_ID: str = "YLY8AI07VG"
    BEDROCK_MODEL_ARN: str = "arn:aws:bedrock:us-east-1:021891570137:inference-profile/us.anthropic.claude-sonnet-4-6-20251101-v1:0"

    # API Configuration
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    CORS_ORIGINS: List[str] = ["*"]

    # Logging
    LOG_LEVEL: str = "INFO"

    # ✅ Logging config (constants, not settings fields)
    # Logging config (env-driven)
    LOG_BUCKET_NAME: str = "service-now-logs"
    LOG_PREFIX: str = "user_query_logs"
    ENABLE_QUERY_LOGGING: bool = True


    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if isinstance(self.CORS_ORIGINS, str):
            try:
                self.CORS_ORIGINS = json.loads(self.CORS_ORIGINS)
            except json.JSONDecodeError:
                self.CORS_ORIGINS = [self.CORS_ORIGINS]

settings = Settings()
