from pathlib import Path

from src.experiment.systems import all_system_names
from src.notes import NoteEvent
from src.pipelines import transcribe_stems, transcribe_stems_filtered


class HearsEverything:
    """Hears a piano note and a guitar note in every stem (leakage)."""

    name = "fake"
    gives_instrument = True
    remote = False

    def transcribe(self, audio_path: Path) -> list[NoteEvent]:
        return [
            NoteEvent("piano", 60, 0.0, 1.0),
            NoteEvent("guitar", 64, 0.0, 1.0),
        ]


STEMS: dict[str, Path] = {"piano": Path("piano.wav"), "guitar": Path("guitar.wav")}


def test_plain_mod_keeps_leaked_notes_under_the_stem_label() -> None:
    notes = transcribe_stems(HearsEverything(), STEMS)
    assert len(notes) == 4


def test_filtered_mod_keeps_only_each_stems_own_class() -> None:
    notes = transcribe_stems_filtered(HearsEverything(), STEMS)
    assert sorted((note.instrument, note.pitch) for note in notes) == [
        ("guitar", 64),
        ("piano", 60),
    ]


def test_filtered_mod_is_offered_only_with_instrument_labels() -> None:
    names = all_system_names()
    assert "modfilter-yourmt3" in names
    assert "modfilter-basicpitch" not in names
