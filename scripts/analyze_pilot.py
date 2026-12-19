"""Paper tables from a pilot run.

Usage:
    python -m scripts.analyze_pilot <run_id>

Writes to results/<run_id>/:
    table_accuracy.csv     F1 per system x condition (agnostic / aware, onset / onset+offset)
    table_compute.csv      local compute per system (remote systems listed apart)
    table_separation.csv   oracle (clean stems) vs mod (Demucs stems), per transcriber
    song_complexity.csv    per-song density joined with each system's onset F1
    tables.md              the same tables as Markdown, ready to paste
"""

import argparse
import json
from pathlib import Path

from src import paths
from src.data.slakh import list_songs
from src.experiment.complexity import measure
from src.experiment.runner import RunSettings, read_csv, reference_excerpt, write_csv

ACCURACY_COLUMNS: tuple[tuple[str, str], ...] = (
    ("agnostic", "onset"),
    ("agnostic", "onset_offset"),
    ("aware", "onset"),
    ("aware", "onset_offset"),
)


def lookup(rows: list[dict[str, str]], **wanted: str) -> dict[str, str] | None:
    for row in rows:
        if all(row[key] == value for key, value in wanted.items()):
            return row
    return None


def accuracy_table(summary: list[dict[str, str]]) -> list[dict[str, str]]:
    table = []
    for condition, system in sorted({(row["condition"], row["system"]) for row in summary}):
        line = {"condition": condition, "system": system}
        for view, metric in ACCURACY_COLUMNS:
            found = lookup(summary, condition=condition, system=system, view=view, metric=metric)
            line[f"{view}_{metric}_f1"] = found["f1"] if found else ""
        table.append(line)
    return table


def aware_onset_f1(
    summary: list[dict[str, str]], condition: str, system: str
) -> float | None:
    found = lookup(summary, condition=condition, system=system, view="aware", metric="onset")
    return float(found["f1"]) if found else None


def separation_row(
    summary: list[dict[str, str]], transcriber: str, condition: str
) -> dict[str, str | float] | None:
    """Oracle vs both MOD versions; cost = oracle F1 minus MOD F1."""
    oracle = aware_onset_f1(summary, condition, f"oracle-{transcriber}")
    if oracle is None:
        return None
    line: dict[str, str | float] = {
        "transcriber": transcriber, "condition": condition, "oracle_f1": oracle
    }
    found_any = False
    for shape in ("mod", "modfilter"):
        modular = aware_onset_f1(summary, condition, f"{shape}-{transcriber}")
        line[f"{shape}_f1"] = "" if modular is None else modular
        line[f"{shape}_cost"] = "" if modular is None else round(oracle - modular, 4)
        found_any = found_any or modular is not None
    return line if found_any else None


def separation_table(summary: list[dict[str, str]]) -> list[dict[str, str | float]]:
    """Aware onset F1 lost to separation: oracle stems vs Demucs stems."""
    systems = {row["system"] for row in summary}
    transcribers = sorted({name.split("-", 1)[1] for name in systems})
    conditions = sorted({row["condition"] for row in summary})
    rows = [separation_row(summary, t, c) for t in transcribers for c in conditions]
    return [row for row in rows if row is not None]


def complexity_table(
    run_dir: Path, dataset: str | None, scores: list[dict[str, str]]
) -> list[dict[str, str | float]]:
    settings = RunSettings(**json.loads((run_dir / "settings.json").read_text()))
    songs = list_songs(paths.datasets_dir() / (dataset or settings.dataset))
    systems = sorted({row["system"] for row in scores})
    table = []
    for song in songs:
        reference = reference_excerpt(song, settings)
        if not reference:
            continue
        seconds = settings.excerpt_length_s or max(note.offset for note in reference)
        line: dict[str, str | float] = {"song": song.name, **measure(reference, seconds).__dict__}
        for system in systems:
            found = lookup(scores, song=song.name, condition="clean", system=system, view="agnostic", metric="onset")
            line[f"{system}_agnostic_onset_f1"] = found["f1"] if found else ""
        table.append(line)
    return table


def markdown(rows: list[dict], title: str) -> str:
    if not rows:
        return f"## {title}\n\n(no rows)\n"
    headers = list(rows[0].keys())
    lines = [f"## {title}", "", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(row[header]) for header in headers) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_id")
    parser.add_argument("--dataset", help="folder name inside datasets/; default: from settings.json")
    args = parser.parse_args()
    run_dir = paths.runs_dir() / args.run_id
    out_dir = paths.results_dir() / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = read_csv(run_dir / "summary_accuracy.csv")
    compute = read_csv(run_dir / "summary_compute.csv")
    scores = read_csv(run_dir / "scores.csv")
    tables = {
        "table_accuracy": ("Accuracy (F1, micro-averaged over songs)", accuracy_table(summary)),
        "table_compute": ("Compute per excerpt (warm-up excluded)", compute),
        "table_separation": ("Cost of separation (aware onset F1)", separation_table(summary)),
        "song_complexity": ("Song complexity vs agnostic onset F1 (clean)", complexity_table(run_dir, args.dataset, scores)),
    }
    sections = []
    for name, (title, rows) in tables.items():
        write_csv(rows, out_dir / f"{name}.csv")
        sections.append(markdown(rows, title))
    (out_dir / "tables.md").write_text("\n".join(sections), encoding="utf-8")
    print("\n".join(sections))


if __name__ == "__main__":
    main()
