from __future__ import annotations


class TranscriberUserError(Exception):
    """An error that should be shown to a non-technical Windows user."""

    def __init__(self, message: str, *, details: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details

    def __str__(self) -> str:
        if self.details:
            return f"{self.message}\n\nDetails:\n{self.details}"
        return self.message


class TranscriptionCancelled(TranscriberUserError):
    """Raised when the user deliberately cancels a running transcription."""

    def __init__(self, message: str = "Die Transkription wurde abgebrochen.") -> None:
        super().__init__(message)
