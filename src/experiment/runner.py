"""Run one system on songs under conditions; write its scores, compute rows and predictions.

One system per process, so its memory numbers include only its own models.
Layout in runs/<run_id>/:
    parts/<system>_scores.csv, parts/<system>_compute.csv   (one pair per system)
    scores.csv, compute.csv, summary_accuracy.csv, summary_compute.csv   (merged)
    machine.json, settings.json, predictions/<condition>/<song>/<system>.mid
"""

import csv
import json
import shutil
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

from src.data.conditions import CONDITIONS, ExcerptStem, apply_condition, mix, read_excerpt, write_wav
from src.data.slakh import SlakhSong
from src.experiment.scoring import RunKey, ScoreRow, score_song, summarize
from src.experiment.systems import System, SystemFactory
from src.notes import NoteEvent, clip_to_window, notes_from_midi, write_midi
from src.pipelines import SystemInput
from src.profiling.recorder import GpuReader, ResourceRecorder, machine_description

MEASURES: tuple[str, ...] = (
    "wall_seconds",
    "peak_ram_mb",
    "mean_cpu_percent",
    "peak_gpu_memory_mb",
    "mean_gpu_percent",
    "torch_peak_reserved_mb",
)


@dataclass(frozen=True)
class RunSettings:
    run_id: str
    systems: list[str]
    conditions: list[str]
    excerpt_start_s: float
    excerpt_length_s: float | None
    dataset: str = "babyslakh_16k"


@dataclass(frozen=True)
class ComputeRow:
    song: str
    condition: str
    system: str
    wall_seconds: float
    peak_ram_mb: float
    mean_cpu_percent: float
    peak_gpu_memory_mb: float | None
    mean_gpu_percent: float | None
    torch_peak_reserved_mb: float | None
    remote: bool
    warmup: bool
    predicted_notes: int


def excerpt_stems(song: SlakhSong, settings: RunSettings) -> tuple[list[ExcerptStem], int]:
    stems = []
    sample_rate = 0
    for stem in song.stems:
        audio, sample_rate = read_excerpt(
            stem.audio_path, settings.excerpt_start_s, settings.excerpt_length_s
        )
        stems.append(ExcerptStem(stem.instrument, audio))
    return stems, sample_rate


def reference_excerpt(song: SlakhSong, settings: RunSettings) -> list[NoteEvent]:
    start = settings.excerpt_start_s
    length = settings.excerpt_length_s
    end = float("inf") if length is None else start + length
    return clip_to_window(song.reference_notes(), start, end)


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def optional_float(text: str) -> float | None:
    return float(text) if text not in ("", "None") else None


def score_row_from_csv(row: dict[str, str]) -> ScoreRow:
    return ScoreRow(
        row["song"], row["condition"], row["system"], row["view"], row["metric"],
        int(row["matched"]), int(row["predicted"]), int(row["reference"]),
        float(row["precision"]), float(row["recall"]), float(row["f1"]),
    )


def compute_row_from_csv(row: dict[str, str]) -> ComputeRow:
    return ComputeRow(
        row["song"], row["condition"], row["system"],
        float(row["wall_seconds"]), float(row["peak_ram_mb"]), float(row["mean_cpu_percent"]),
        optional_float(row["peak_gpu_memory_mb"]), optional_float(row["mean_gpu_percent"]),
        optional_float(row["torch_peak_reserved_mb"]),
        row["remote"] == "True", row["warmup"] == "True", int(row["predicted_notes"]),
    )


def mean_of(rows: list[ComputeRow], field: str) -> float | None:
    values = [getattr(row, field) for row in rows if getattr(row, field) is not None]
    return round(sum(values) / len(values), 2) if values else None


def summarize_compute(rows: list[ComputeRow]) -> list[dict]:
    """Mean of each measure per (condition, system), warm-up runs left out."""
    groups: dict[tuple[str, str], list[ComputeRow]] = {}
    for row in rows:
        if not row.warmup:
            groups.setdefault((row.condition, row.system), []).append(row)
    summary = []
    for (condition, system), members in sorted(groups.items()):
        means = {field: mean_of(members, field) for field in MEASURES}
        summary.append(
            {"condition": condition, "system": system, "runs": len(members),
             "remote": members[0].remote, **means}
        )
    return summary


def merge_parts(run_dir: Path) -> None:
    """Combine every system's part files into the run's tables and summaries."""
    scores: list[ScoreRow] = []
    compute: list[ComputeRow] = []
    for path in sorted((run_dir / "parts").glob("*_scores.csv")):
        scores.extend(score_row_from_csv(row) for row in read_csv(path))
    for path in sorted((run_dir / "parts").glob("*_compute.csv")):
        compute.extend(compute_row_from_csv(row) for row in read_csv(path))
    write_csv([row.as_dict() for row in scores], run_dir / "scores.csv")
    write_csv([row.as_dict() for row in summarize(scores)], run_dir / "summary_accuracy.csv")
    write_csv([asdict(row) for row in compute], run_dir / "compute.csv")
    write_csv(summarize_compute(compute), run_dir / "summary_compute.csv")


def write_run_info(settings: RunSettings, run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "settings.json").write_text(json.dumps(asdict(settings), indent=2))
    (run_dir / "machine.json").write_text(json.dumps(machine_description(), indent=2))


class SystemRun:
    """Runs one system over every song and condition."""

    def __init__(self, system_name: str, settings: RunSettings, songs: list[SlakhSong], run_dir: Path) -> None:
        self.settings = settings
        self.songs = songs
        self.run_dir = run_dir
        self.gpu_baseline_mb = GpuReader().memory_mb()
        self.system: System = SystemFactory().build(system_name)
        self.scores: list[ScoreRow] = []
        self.compute: list[ComputeRow] = []

    def predictions_path(self, key: RunKey) -> Path:
        return self.run_dir / "predictions" / key.condition / key.song / f"{key.system}.mid"

    def run_one(self, given: SystemInput, key: RunKey, reference: list[NoteEvent]) -> None:
        with ResourceRecorder(self.gpu_baseline_mb) as recorder:
            predicted = self.system.run(given)
        usage = recorder.usage
        # Score the MIDI file the user gets, not the notes before saving:
        # MIDI merges overlapping same-pitch notes, which changes offsets.
        # Rescoring from saved files then gives the same numbers.
        predicted = notes_from_midi(write_midi(predicted, self.predictions_path(key)))
        self.scores.extend(score_song(key, reference, predicted, self.system.gives_instrument))
        self.compute.append(
            ComputeRow(
                key.song, key.condition, key.system,
                round(usage.wall_seconds, 3), round(usage.peak_ram_mb, 1),
                round(usage.mean_cpu_percent, 1), usage.peak_gpu_memory_mb,
                usage.mean_gpu_percent, usage.torch_peak_reserved_mb,
                self.system.transcriber.remote, not self.compute, len(predicted),
            )
        )
        print(f"  {key.system:<18} {usage.wall_seconds:6.1f}s  {len(predicted)} notes", flush=True)

    def run_song_condition(self, song: SlakhSong, condition_name: str) -> None:
        stems, sample_rate = excerpt_stems(song, self.settings)
        stems = apply_condition(stems, CONDITIONS[condition_name], sample_rate)
        work_dir = self.run_dir / "audio" / condition_name / song.name / self.system.name
        mix_path = write_wav(mix(stems), sample_rate, work_dir / "mix.wav")
        given = SystemInput(mix_path, stems, sample_rate, work_dir)
        reference = reference_excerpt(song, self.settings)
        print(f"{song.name} [{condition_name}] {len(reference)} reference notes", flush=True)
        try:
            self.run_one(given, RunKey(song.name, condition_name, self.system.name), reference)
        except Exception:
            print(f"  [error] {self.system.name}\n{traceback.format_exc()}", flush=True)

    def run(self) -> None:
        for condition_name in self.settings.conditions:
            for song in self.songs:
                self.run_song_condition(song, condition_name)
                self.save()

    def save(self) -> None:
        parts = self.run_dir / "parts"
        write_csv([row.as_dict() for row in self.scores], parts / f"{self.system.name}_scores.csv")
        write_csv([asdict(row) for row in self.compute], parts / f"{self.system.name}_compute.csv")


def copy_summaries(run_dir: Path, results_dir: Path) -> Path:
    target = results_dir / run_dir.name
    target.mkdir(parents=True, exist_ok=True)
    for name in ("summary_accuracy.csv", "summary_compute.csv", "machine.json", "settings.json"):
        if (run_dir / name).exists():
            shutil.copy2(run_dir / name, target / name)
    return target
