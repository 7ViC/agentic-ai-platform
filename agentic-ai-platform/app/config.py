"""
Application configuration using Pydantic Settings.
Loads from environment variables and .env file.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # Application
    app_name: str = "Agentic AI Enterprise Operations Platform"
    app_env: str = "development"
    app_debug: bool = True
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"

    # LLM — Google Gemini
    google_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 4096

    # BigQuery
    gcp_project_id: str = ""
    bq_dataset: str = "agentic_platform"
    bq_location: str = "US"

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # GCP
    gcp_region: str = "us-central1"

    # Security
    api_secret_key: str = "change-this-in-production"

    # Agent Config
    agent_max_iterations: int = 10
    agent_timeout_seconds: int = 120
    orchestrator_max_concurrent_agents: int = 5

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    @property
    def bq_full_dataset(self) -> str:
        return f"{self.gcp_project_id}.{self.bq_dataset}"


@lru_cache()
def get_settings() -> Settings:
    return Settings()
