"""Spotify basic-pitch: pitched notes, no instrument labels."""

from pathlib import Path

from src.notes import NoteEvent
from src.transcribers.base import TranscriberUnavailable


class BasicPitchTranscriber:
    name = "basicpitch"
    gives_instrument = False
    remote = False

    def __init__(self) -> None:
        try:
            from basic_pitch import ICASSP_2022_MODEL_PATH
            from basic_pitch.inference import Model, predict
        except ImportError as error:
            raise TranscriberUnavailable(f"basic-pitch is not installed: {error}") from error
        self.predict = predict
        self.model = Model(ICASSP_2022_MODEL_PATH)

    def transcribe(self, audio_path: Path) -> list[NoteEvent]:
        _, _, note_events = self.predict(str(audio_path), self.model)
        notes = []
        for onset, offset, pitch, amplitude, _ in note_events:
            notes.append(NoteEvent(None, int(pitch), float(onset), float(offset), float(amplitude)))
        return notes
