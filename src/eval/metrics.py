"""Note-level precision / recall / F1 with the MT3 matching rules (via mir_eval).

Onset: same pitch, onset within 50 ms.
Onset+offset: also offset within max(50 ms, 20% of the reference duration).
"""

from dataclasses import dataclass

import mir_eval
import numpy as np

from src.notes import INSTRUMENT_CLASSES, NoteEvent, collapse_drums

ONSET_TOLERANCE_S: float = 0.05
OFFSET_RATIO: float = 0.2
OFFSET_MIN_TOLERANCE_S: float = 0.05
MIN_DURATION_S: float = 0.01

METRIC_ONSET = "onset"
METRIC_ONSET_OFFSET = "onset_offset"


@dataclass(frozen=True)
class MatchCounts:
    matched: int
    predicted: int
    reference: int

    def __add__(self, other: "MatchCounts") -> "MatchCounts":
        return MatchCounts(
            self.matched + other.matched,
            self.predicted + other.predicted,
            self.reference + other.reference,
        )

    @property
    def precision(self) -> float:
        return self.matched / self.predicted if self.predicted else 0.0

    @property
    def recall(self) -> float:
        return self.matched / self.reference if self.reference else 0.0

    @property
    def f1(self) -> float:
        total = self.precision + self.recall
        return 2 * self.precision * self.recall / total if total else 0.0


EMPTY = MatchCounts(0, 0, 0)


def to_arrays(notes: list[NoteEvent]) -> tuple[np.ndarray, np.ndarray]:
    """Intervals (n, 2) in seconds and pitches in Hz, as mir_eval expects."""
    if not notes:
        return np.zeros((0, 2)), np.zeros(0)
    intervals = np.array(
        [[note.onset, max(note.offset, note.onset + MIN_DURATION_S)] for note in notes]
    )
    pitches = mir_eval.util.midi_to_hz(np.array([note.pitch for note in notes], dtype=float))
    return intervals, pitches


def count_matches(
    reference: list[NoteEvent], predicted: list[NoteEvent], use_offsets: bool
) -> MatchCounts:
    if not reference or not predicted:
        return MatchCounts(0, len(predicted), len(reference))
    ref_intervals, ref_pitches = to_arrays(reference)
    est_intervals, est_pitches = to_arrays(predicted)
    matches = mir_eval.transcription.match_notes(
        ref_intervals,
        ref_pitches,
        est_intervals,
        est_pitches,
        onset_tolerance=ONSET_TOLERANCE_S,
        offset_ratio=OFFSET_RATIO if use_offsets else None,
        offset_min_tolerance=OFFSET_MIN_TOLERANCE_S,
    )
    return MatchCounts(len(matches), len(predicted), len(reference))


def of_class(notes: list[NoteEvent], instrument: str) -> list[NoteEvent]:
    return [note for note in notes if note.instrument == instrument]


def pitched_only(notes: list[NoteEvent]) -> list[NoteEvent]:
    return [note for note in notes if note.instrument != "drums"]


def agnostic_counts(
    reference: list[NoteEvent], predicted: list[NoteEvent], use_offsets: bool
) -> MatchCounts:
    """All pitched notes pooled, instrument ignored. Drums left out."""
    return count_matches(pitched_only(reference), pitched_only(predicted), use_offsets)


def per_class_counts(
    reference: list[NoteEvent], predicted: list[NoteEvent], use_offsets: bool
) -> dict[str, MatchCounts]:
    """Match only within each class. Drums are collapsed and scored on onset only."""
    reference = collapse_drums(reference)
    predicted = collapse_drums(predicted)
    counts = {}
    for instrument in INSTRUMENT_CLASSES:
        offsets_apply = use_offsets and instrument != "drums"
        counts[instrument] = count_matches(
            of_class(reference, instrument), of_class(predicted, instrument), offsets_apply
        )
    return counts


def aware_counts(
    reference: list[NoteEvent], predicted: list[NoteEvent], use_offsets: bool
) -> MatchCounts:
    """Instrument-aware score: per-class counts summed (micro average)."""
    total = EMPTY
    for counts in per_class_counts(reference, predicted, use_offsets).values():
        total = total + counts
    return total
