"""Application-specific exceptions."""


class ApplicationError(Exception):
    """Base exception for expected application errors."""

    status_code = 500


class InvalidImageError(ApplicationError):
    """Raised when an input file cannot be decoded as an image."""

    status_code = 400


class ModelLoadError(ApplicationError):
    """Raised when a configured OCR model cannot be loaded."""

    status_code = 503


class OCRInferenceError(ApplicationError):
    """Raised when OCR inference fails after the model has loaded."""

    status_code = 500

