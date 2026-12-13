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
    documents_dir: Path = Path("data/documents")
    assessments_dir: Path = Path("data/assessments")
    single_assessments_dir: Path = Path("data/single_assessments")
    reference_documents_dir: Path = Path("data/reference_documents")
    reference_catalogues_dir: Path = Path("data/reference_catalogues")
    model_checkpoints_dir: Path = Path("models/checkpoints")
    model_cache_dir: Path = Path("models/checkpoints/huggingface")
    trocr_model_name: str = "microsoft/trocr-base-handwritten"
    trocr_printed_model_name: str = "microsoft/trocr-base-printed"
    ocr_max_new_tokens: int = Field(default=128, ge=1, le=512)
    pdf_render_dpi: int = Field(default=150, ge=72, le=300)
    assessment_render_dpi: int = Field(default=120, ge=72, le=200)
    max_document_upload_bytes: int = Field(default=50 * 1024 * 1024, ge=1)
    max_free_text_chars: int = Field(default=100_000, ge=1, le=1_000_000)
    max_pdf_pages: int = Field(default=100, ge=1, le=1000)
    experiment_reports_dir: Path = Path("reports/experiments")
    web_dir: Path = Path("web")

    def resolve_path(self, path: Path) -> Path:
        """Resolve a configured path against the project root if it is relative."""
        if path.is_absolute():
            return path
        return PROJECT_ROOT / path


settings = Settings()

