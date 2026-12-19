"""Turn one system's notes for one song into score rows, and sum rows into tables."""

from dataclasses import asdict, dataclass

from src.eval.metrics import (
    METRIC_ONSET,
    METRIC_ONSET_OFFSET,
    MatchCounts,
    agnostic_counts,
    aware_counts,
    per_class_counts,
)
from src.notes import NoteEvent

VIEW_AGNOSTIC = "agnostic"
VIEW_AWARE = "aware"


@dataclass(frozen=True)
class ScoreRow:
    song: str
    condition: str
    system: str
    view: str
    metric: str
    matched: int
    predicted: int
    reference: int
    precision: float
    recall: float
    f1: float

    def as_dict(self) -> dict[str, str | int | float]:
        return asdict(self)


@dataclass(frozen=True)
class RunKey:
    song: str
    condition: str
    system: str


def make_row(key: RunKey, view: str, metric: str, counts: MatchCounts) -> ScoreRow:
    return ScoreRow(
        key.song,
        key.condition,
        key.system,
        view,
        metric,
        counts.matched,
        counts.predicted,
        counts.reference,
        round(counts.precision, 4),
        round(counts.recall, 4),
        round(counts.f1, 4),
    )


def score_song(
    key: RunKey,
    reference: list[NoteEvent],
    predicted: list[NoteEvent],
    gives_instrument: bool,
) -> list[ScoreRow]:
    """Agnostic rows always; aware and per-class rows only if labels exist."""
    rows = []
    for metric in (METRIC_ONSET, METRIC_ONSET_OFFSET):
        use_offsets = metric == METRIC_ONSET_OFFSET
        rows.append(make_row(key, VIEW_AGNOSTIC, metric, agnostic_counts(reference, predicted, use_offsets)))
        if not gives_instrument:
            continue
        rows.append(make_row(key, VIEW_AWARE, metric, aware_counts(reference, predicted, use_offsets)))
        for instrument, counts in per_class_counts(reference, predicted, use_offsets).items():
            rows.append(make_row(key, f"class:{instrument}", metric, counts))
    return rows


def summarize(rows: list[ScoreRow]) -> list[ScoreRow]:
    """Micro-average over songs: sum counts per (condition, system, view, metric)."""
    totals: dict[tuple[str, str, str, str], MatchCounts] = {}
    for row in rows:
        group = (row.condition, row.system, row.view, row.metric)
        counts = MatchCounts(row.matched, row.predicted, row.reference)
        totals[group] = totals.get(group, MatchCounts(0, 0, 0)) + counts
    summary = []
    for (condition, system, view, metric), counts in sorted(totals.items()):
        summary.append(make_row(RunKey("ALL", condition, system), view, metric, counts))
    return summary
