"""Pretrained MT3-family models (MT3, YourMT3+) through the mt3-infer package.

Both output General MIDI programs, so each note gets an instrument class.
"""

import tempfile
from pathlib import Path

import librosa
import numpy as np

from src import paths
from src.notes import NoteEvent, notes_from_midi
from src.transcribers.base import TranscriberUnavailable

MODEL_SAMPLE_RATE: int = 16000


def read_mono_16k(audio_path: Path) -> np.ndarray:
    audio, _ = librosa.load(str(audio_path), sr=MODEL_SAMPLE_RATE, mono=True)
    return audio.astype(np.float32)


class Mt3FamilyTranscriber:
    gives_instrument = True
    remote = False

    def __init__(self, name: str, model_id: str) -> None:
        self.name = name
        paths.point_model_caches_at_work_dir()
        try:
            import torch
            from mt3_infer import load_model
        except ImportError as error:
            raise TranscriberUnavailable(f"mt3-infer is not installed: {error}") from error
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = load_model(model_id, device=device)

    def transcribe(self, audio_path: Path) -> list[NoteEvent]:
        audio = read_mono_16k(audio_path)
        if not np.any(audio):
            return []
        midi = self.model.transcribe(audio, sr=MODEL_SAMPLE_RATE)
        with tempfile.TemporaryDirectory() as folder:
            midi_path = Path(folder) / "prediction.mid"
            midi.save(str(midi_path))
            return notes_from_midi(midi_path)


def yourmt3() -> Mt3FamilyTranscriber:
    return Mt3FamilyTranscriber("yourmt3", "yourmt3")


def mt3() -> Mt3FamilyTranscriber:
    return Mt3FamilyTranscriber("mt3", "mt3_pytorch")
