"""The two system shapes under test, independent of which transcriber is used.

E2E:    mix -> transcriber -> notes (labels from the transcriber)
MOD:    mix -> Demucs 6 stems -> transcriber per stem -> notes (label = stem)
MODFILTER: like MOD, but each stem keeps only the notes the transcriber
        itself labels with that stem's class (drops leaked notes)
ORACLE: clean reference stems -> transcriber per stem (upper bound for MOD)
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from src.data.conditions import ExcerptStem, mix, write_wav
from src.notes import NoteEvent, with_instrument
from src.transcribers.base import Transcriber

Separator = Callable[[Path, Path], dict[str, Path]]


@dataclass(frozen=True)
class SystemInput:
    mix_path: Path
    stems: list[ExcerptStem]
    sample_rate: int
    work_dir: Path


def run_end_to_end(transcriber: Transcriber, given: SystemInput) -> list[NoteEvent]:
    return transcriber.transcribe(given.mix_path)


def transcribe_stems(transcriber: Transcriber, stem_paths: dict[str, Path]) -> list[NoteEvent]:
    """Label every note with the class of the stem it came from."""
    notes = []
    for instrument, path in stem_paths.items():
        notes.extend(with_instrument(transcriber.transcribe(path), instrument))
    return notes


def keep_own_class(notes: list[NoteEvent], instrument: str) -> list[NoteEvent]:
    return [note for note in notes if note.instrument == instrument]


def transcribe_stems_filtered(
    transcriber: Transcriber, stem_paths: dict[str, Path]
) -> list[NoteEvent]:
    """Keep only the notes the transcriber says belong to the stem's class."""
    notes = []
    for instrument, path in stem_paths.items():
        notes.extend(keep_own_class(transcriber.transcribe(path), instrument))
    return notes


def run_modular_filtered(
    transcriber: Transcriber, separate: Separator, given: SystemInput
) -> list[NoteEvent]:
    separated = separate(given.mix_path, given.work_dir / "demucs")
    return transcribe_stems_filtered(transcriber, separated)


def run_modular(
    transcriber: Transcriber, separate: Separator, given: SystemInput
) -> list[NoteEvent]:
    separated = separate(given.mix_path, given.work_dir / "demucs")
    return transcribe_stems(transcriber, separated)


def write_oracle_stems(given: SystemInput) -> dict[str, Path]:
    """One WAV per class: the sum of the reference stems of that class."""
    by_class: dict[str, list[ExcerptStem]] = {}
    for stem in given.stems:
        by_class.setdefault(stem.instrument, []).append(stem)
    paths = {}
    for instrument, stems in by_class.items():
        paths[instrument] = write_wav(
            mix(stems), given.sample_rate, given.work_dir / "oracle" / f"{instrument}.wav"
        )
    return paths


def run_oracle(transcriber: Transcriber, given: SystemInput) -> list[NoteEvent]:
    return transcribe_stems(transcriber, write_oracle_stems(given))
