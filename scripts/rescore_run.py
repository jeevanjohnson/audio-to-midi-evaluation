"""Score a finished run again from its saved predictions, without the GPU.

Usage:
    python -m scripts.rescore_run <run_id> [--dataset slakh_test_16k]

Use after a change to the reference notes or the metrics. Rewrites
parts/<system>_scores.csv and the merged tables; compute rows are kept.
"""

import argparse
import json
from pathlib import Path

from src import paths
from src.data.slakh import SlakhSong, list_songs
from src.experiment.runner import RunSettings, merge_parts, reference_excerpt, write_csv
from src.experiment.scoring import RunKey, ScoreRow, score_song
from src.experiment.systems import labels_instruments
from src.notes import notes_from_midi


def read_settings(run_dir: Path, dataset: str | None) -> RunSettings:
    saved = json.loads((run_dir / "settings.json").read_text(encoding="utf-8"))
    if dataset:
        saved["dataset"] = dataset
    return RunSettings(**saved)


def systems_in(run_dir: Path) -> list[str]:
    return sorted(path.name.removesuffix("_scores.csv") for path in (run_dir / "parts").glob("*_scores.csv"))


def rescore_system(
    system: str, songs: list[SlakhSong], settings: RunSettings, run_dir: Path
) -> list[ScoreRow]:
    rows = []
    for condition in sorted(path.name for path in (run_dir / "predictions").iterdir()):
        for song in songs:
            prediction = run_dir / "predictions" / condition / song.name / f"{system}.mid"
            if not prediction.exists():
                continue
            key = RunKey(song.name, condition, system)
            reference = reference_excerpt(song, settings)
            rows.extend(score_song(key, reference, notes_from_midi(prediction), labels_instruments(system)))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_id")
    parser.add_argument("--dataset", help="folder name inside datasets/; default: from settings.json")
    args = parser.parse_args()

    run_dir = paths.runs_dir() / args.run_id
    settings = read_settings(run_dir, args.dataset)
    songs = list_songs(paths.datasets_dir() / settings.dataset)
    for system in systems_in(run_dir):
        rows = rescore_system(system, songs, settings, run_dir)
        write_csv([row.as_dict() for row in rows], run_dir / "parts" / f"{system}_scores.csv")
        print(f"{system}: {len(rows)} rows", flush=True)
    merge_parts(run_dir)


if __name__ == "__main__":
    main()
