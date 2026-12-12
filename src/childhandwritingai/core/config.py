"""Application settings and project-relative paths."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Environment-backed settings for the application."""

    model_config = SettingsConfigDict(
        env_prefix="CHAI_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "ChildHandwritingAI"
    log_level: str = "INFO"
    raw_images_dir: Path = Path("data/raw_images")
    processed_images_dir: Path = Path("data/processed_images")
    line_crops_dir: Path = Path("data/line_crops")
    annotations_dir: Path = Path("data/annotations")
    model_checkpoints_dir: Path = Path("models/checkpoints")
    model_cache_dir: Path = Path("models/checkpoints/huggingface")
    trocr_model_name: str = "microsoft/trocr-base-handwritten"
    ocr_max_new_tokens: int = Field(default=128, ge=1, le=512)
    experiment_reports_dir: Path = Path("reports/experiments")
    web_dir: Path = Path("web")

    def resolve_path(self, path: Path) -> Path:
        """Resolve a configured path against the project root if it is relative."""
        if path.is_absolute():
            return path
        return PROJECT_ROOT / path


settings = Settings()

