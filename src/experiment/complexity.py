"""How musically dense a reference excerpt is: notes per second, polyphony, instruments."""

from dataclasses import dataclass

from src.notes import NoteEvent


@dataclass(frozen=True)
class Complexity:
    notes_per_second: float
    max_polyphony: int
    mean_polyphony: float
    instrument_classes: int


def polyphony_profile(notes: list[NoteEvent], step_s: float = 0.05) -> list[int]:
    """How many notes sound at each time step."""
    if not notes:
        return []
    end = max(note.offset for note in notes)
    steps = int(end / step_s) + 1
    counts = [0] * steps
    for note in notes:
        first = int(note.onset / step_s)
        last = max(first + 1, int(note.offset / step_s))
        for index in range(first, min(last, steps)):
            counts[index] += 1
    return counts


def measure(notes: list[NoteEvent], excerpt_seconds: float) -> Complexity:
    pitched = [note for note in notes if note.instrument != "drums"]
    profile = polyphony_profile(pitched)
    sounding = [count for count in profile if count > 0]
    return Complexity(
        notes_per_second=round(len(notes) / excerpt_seconds, 2),
        max_polyphony=max(profile, default=0),
        mean_polyphony=round(sum(sounding) / len(sounding), 2) if sounding else 0.0,
        instrument_classes=len({note.instrument for note in notes}),
    )
