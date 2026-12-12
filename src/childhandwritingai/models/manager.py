"""Thread-safe lazy management of the configured OCR model."""

import threading
from collections.abc import Callable

from childhandwritingai.core.config import settings
from childhandwritingai.models.trocr_engine import TrOCREngine


class ModelManager:
    """Load one OCR engine on first use and reuse it for subsequent requests."""

    def __init__(
        self, engine_factory: Callable[[], TrOCREngine] | None = None
    ) -> None:
        self._engine_factory = engine_factory or self._create_engine
        self._engine: TrOCREngine | None = None
        self._lock = threading.Lock()

    def get_engine(self) -> TrOCREngine:
        """Return the shared engine, loading it once when first requested."""
        if self._engine is None:
            with self._lock:
                if self._engine is None:
                    self._engine = self._engine_factory()
        return self._engine

    @staticmethod
    def _create_engine() -> TrOCREngine:
        """Construct the configured TrOCR backend using the local model cache."""
        return TrOCREngine(
            model_name=settings.trocr_model_name,
            cache_dir=settings.resolve_path(settings.model_cache_dir),
        )


model_manager = ModelManager()
