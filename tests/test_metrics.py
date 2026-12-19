from dataclasses import replace

import pytest

from src.eval.metrics import agnostic_counts, aware_counts, per_class_counts
from src.notes import NoteEvent, clip_to_window, program_to_class


def scale(instrument: str = "piano") -> list[NoteEvent]:
    """Eight one-second notes, one per second."""
    return [NoteEvent(instrument, 60 + step, float(step), step + 1.0) for step in range(8)]


def shifted(notes: list[NoteEvent], onset_s: float, offset_s: float) -> list[NoteEvent]:
    return [replace(note, onset=note.onset + onset_s, offset=note.offset + offset_s) for note in notes]


@pytest.mark.parametrize("use_offsets", [False, True])
def test_reference_against_itself_is_perfect(use_offsets: bool) -> None:
    notes = scale() + scale("bass")
    assert agnostic_counts(notes, notes, use_offsets).f1 == 1.0
    assert aware_counts(notes, notes, use_offsets).f1 == 1.0


def test_onsets_60ms_late_score_zero() -> None:
    late = shifted(scale(), 0.06, 0.06)
    assert agnostic_counts(scale(), late, use_offsets=False).f1 == 0.0


def test_offset_inside_tolerance_still_matches() -> None:
    late_end = shifted(scale(), 0.0, 0.03)
    assert agnostic_counts(scale(), late_end, use_offsets=True).f1 == 1.0


def test_offset_outside_tolerance_fails_only_offset_metric() -> None:
    late_end = shifted(scale(), 0.0, 0.3)
    assert agnostic_counts(scale(), late_end, use_offsets=True).f1 == 0.0
    assert agnostic_counts(scale(), late_end, use_offsets=False).f1 == 1.0


def test_wrong_instrument_counts_only_in_aware_view() -> None:
    reference = scale("piano")
    predicted = scale("guitar")
    assert agnostic_counts(reference, predicted, use_offsets=False).f1 == 1.0
    assert aware_counts(reference, predicted, use_offsets=False).f1 == 0.0


def test_empty_prediction_scores_zero() -> None:
    counts = aware_counts(scale(), [], use_offsets=True)
    assert (counts.f1, counts.reference, counts.predicted) == (0.0, 8, 0)


def test_drums_match_on_onset_whatever_the_pitch() -> None:
    reference = [NoteEvent("drums", 36, 0.0, 0.1), NoteEvent("drums", 42, 1.0, 1.1)]
    predicted = [NoteEvent("drums", 70, 0.01, 0.9), NoteEvent("drums", 20, 1.02, 3.0)]
    assert per_class_counts(reference, predicted, use_offsets=True)["drums"].f1 == 1.0


def test_drums_left_out_of_agnostic_view() -> None:
    reference = scale() + [NoteEvent("drums", 60, 0.0, 0.1)]
    assert agnostic_counts(reference, scale(), use_offsets=False).f1 == 1.0


def test_program_classes() -> None:
    assert program_to_class(0, is_drum=True) == "drums"
    assert program_to_class(1, is_drum=False) == "piano"
    assert program_to_class(30, is_drum=False) == "guitar"
    assert program_to_class(33, is_drum=False) == "bass"
    assert program_to_class(53, is_drum=False) == "vocals"
    assert program_to_class(48, is_drum=False) == "other"


def test_clip_to_window_shifts_and_cuts() -> None:
    notes = [NoteEvent("piano", 60, 0.5, 1.0), NoteEvent("piano", 62, 2.0, 9.0)]
    assert clip_to_window(notes, 1.0, 5.0) == [NoteEvent("piano", 62, 1.0, 4.0)]
