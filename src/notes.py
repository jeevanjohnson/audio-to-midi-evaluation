"""The note event every system outputs, and the six instrument classes.

Classes match the htdemucs_6s sources so modular stems line up with labels.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import pretty_midi

INSTRUMENT_CLASSES: tuple[str, ...] = ("vocals", "drums", "bass", "guitar", "piano", "other")

# Drums have no musical pitch, so every drum note is scored at this one pitch.
DRUM_PITCH: int = 60

# A representative General MIDI program per class, used when writing MIDI.
CLASS_PROGRAMS: dict[str, int] = {
    "vocals": 52,
    "drums": 0,
    "bass": 33,
    "guitar": 25,
    "piano": 0,
    "other": 48,
}


@dataclass(frozen=True)
class NoteEvent:
    instrument: str | None
    pitch: int
    onset: float
    offset: float
    confidence: float | None = None


def program_to_class(program: int, is_drum: bool) -> str:
    if is_drum:
        return "drums"
    if 0 <= program <= 7:
        return "piano"
    if 24 <= program <= 31:
        return "guitar"
    if 32 <= program <= 39:
        return "bass"
    if 52 <= program <= 54:
        return "vocals"
    return "other"


def collapse_drums(notes: list[NoteEvent]) -> list[NoteEvent]:
    return [
        replace(note, pitch=DRUM_PITCH) if note.instrument == "drums" else note
        for note in notes
    ]


def with_instrument(notes: list[NoteEvent], instrument: str) -> list[NoteEvent]:
    return [replace(note, instrument=instrument) for note in notes]


def clip_to_window(notes: list[NoteEvent], start: float, end: float) -> list[NoteEvent]:
    """Keep notes whose onset falls in [start, end), shifted so start becomes 0.

    Offsets past the window end are cut to the window end.
    """
    kept = []
    for note in notes:
        if not start <= note.onset < end:
            continue
        kept.append(
            replace(note, onset=note.onset - start, offset=min(note.offset, end) - start)
        )
    return kept


def transpose(notes: list[NoteEvent], semitones: int) -> list[NoteEvent]:
    return [replace(note, pitch=note.pitch + semitones) for note in notes]


def shift(notes: list[NoteEvent], seconds: float) -> list[NoteEvent]:
    return [
        replace(note, onset=note.onset + seconds, offset=note.offset + seconds)
        for note in notes
    ]


def notes_from_midi(path: Path, instrument: str | None = None) -> list[NoteEvent]:
    """Read every note of a MIDI file.

    The class comes from each track's program unless `instrument` overrides it.
    """
    midi = pretty_midi.PrettyMIDI(str(path))
    notes = []
    for track in midi.instruments:
        label = instrument or program_to_class(track.program, track.is_drum)
        for note in track.notes:
            notes.append(NoteEvent(label, note.pitch, note.start, note.end))
    return notes


def write_midi(notes: list[NoteEvent], path: Path) -> Path:
    """Write one MIDI track per instrument class (unlabeled notes go to piano)."""
    midi = pretty_midi.PrettyMIDI()
    tracks: dict[str, pretty_midi.Instrument] = {}
    for note in notes:
        label = note.instrument or "piano"
        if label not in tracks:
            tracks[label] = pretty_midi.Instrument(
                program=CLASS_PROGRAMS[label], is_drum=label == "drums", name=label
            )
        velocity = 100 if note.confidence is None else max(1, round(note.confidence * 127))
        tracks[label].notes.append(
            pretty_midi.Note(velocity, note.pitch, note.onset, max(note.offset, note.onset + 0.01))
        )
    midi.instruments = list(tracks.values())
    path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(path))
    return path
