"""What every transcriber looks like to the pipelines."""

from pathlib import Path
from typing import Protocol

from src.notes import NoteEvent


class TranscriberUnavailable(RuntimeError):
    """The transcriber cannot run on this machine (missing package, key or weights)."""


class Transcriber(Protocol):
    name: str
    # False when the transcriber cannot say which instrument played a note.
    gives_instrument: bool
    # True when the work happens on someone else's hardware (a hosted API).
    remote: bool

    def transcribe(self, audio_path: Path) -> list[NoteEvent]: ...
