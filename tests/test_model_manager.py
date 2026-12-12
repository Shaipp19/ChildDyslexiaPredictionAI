"""Tests for lazy and reusable OCR model management."""

from childhandwritingai.models.manager import ModelManager


def test_model_manager_creates_engine_lazily_and_reuses_it() -> None:
    """The configured engine factory is invoked only once on first use."""
    engine = object()
    factory_calls = 0

    def create_engine():
        nonlocal factory_calls
        factory_calls += 1
        return engine

    manager = ModelManager(engine_factory=create_engine)

    assert factory_calls == 0
    assert manager.get_engine() is engine
    assert manager.get_engine() is engine
    assert factory_calls == 1
