"""Pilot: pretrained transcribers in E2E / MOD / ORACLE shapes on BabySlakh.

Usage:
    python -m scripts.run_pilot --songs 3 --systems e2e-basicpitch mod-basicpitch
    python -m scripts.run_pilot --conditions clean reverb --length 0   (0 = full song)

Each system runs in its own process so its memory use is measured alone.
Re-using a --run-id adds or replaces those systems in that run.
Writes runs/<run_id>/ in the work dir and copies the summaries to results/.
"""

import argparse
import subprocess
import sys
from datetime import datetime

from src import paths
from src.data.conditions import CONDITIONS
from src.data.slakh import list_songs
from src.experiment.runner import RunSettings, SystemRun, copy_summaries, merge_parts, write_run_info
from src.experiment.systems import all_system_names
from src.transcribers.base import TranscriberUnavailable

DEFAULT_SYSTEMS: list[str] = [
    "e2e-basicpitch",
    "mod-basicpitch",
    "oracle-basicpitch",
    "e2e-mt3",
    "mod-mt3",
    "modfilter-mt3",
    "oracle-mt3",
    "e2e-yourmt3",
    "mod-yourmt3",
    "modfilter-yourmt3",
    "oracle-yourmt3",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="babyslakh_16k", help="folder name inside datasets/")
    parser.add_argument("--songs", type=int, default=0, help="first N songs; 0 = all")
    parser.add_argument("--systems", nargs="+", default=DEFAULT_SYSTEMS, choices=all_system_names())
    parser.add_argument("--conditions", nargs="+", default=["clean"], choices=list(CONDITIONS))
    parser.add_argument("--start", type=float, default=30.0, help="excerpt start (s)")
    parser.add_argument("--length", type=float, default=30.0, help="excerpt length (s); 0 = to the end")
    parser.add_argument("--run-id", default=datetime.now().strftime("pilot_%Y%m%d_%H%M%S"))
    parser.add_argument("--one-system", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def child_command(system_name: str, run_id: str) -> list[str]:
    """This same command line, restricted to one system, run in-process."""
    arguments = sys.argv[1:]
    if "--systems" in arguments:
        start = arguments.index("--systems")
        end = start + 1
        while end < len(arguments) and not arguments[end].startswith("--"):
            end += 1
        arguments = arguments[:start] + arguments[end:]
    if "--run-id" not in arguments:
        arguments += ["--run-id", run_id]
    return [sys.executable, "-m", "scripts.run_pilot", *arguments, "--systems", system_name, "--one-system"]


def run_single_system(args: argparse.Namespace, settings: RunSettings) -> None:
    songs = list_songs(paths.datasets_dir() / args.dataset)
    if args.songs:
        songs = songs[: args.songs]
    run_dir = paths.runs_dir() / args.run_id
    try:
        system_run = SystemRun(args.systems[0], settings, songs, run_dir)
    except TranscriberUnavailable as error:
        print(f"[skip] {args.systems[0]}: {error}", flush=True)
        return
    print(f"[run] {args.systems[0]} on {len(songs)} songs", flush=True)
    system_run.run()


def main() -> None:
    args = parse_args()
    paths.load_env_file()
    paths.point_model_caches_at_work_dir()
    settings = RunSettings(
        run_id=args.run_id,
        systems=args.systems,
        conditions=args.conditions,
        excerpt_start_s=args.start,
        excerpt_length_s=args.length or None,
        dataset=args.dataset,
    )
    if args.one_system:
        run_single_system(args, settings)
        return

    run_dir = paths.runs_dir() / args.run_id
    write_run_info(settings, run_dir)
    print(f"run dir {run_dir}", flush=True)
    for system_name in args.systems:
        subprocess.run(child_command(system_name, args.run_id), check=False)
        merge_parts(run_dir)
    print(f"summaries copied to {copy_summaries(run_dir, paths.results_dir())}")


if __name__ == "__main__":
    main()
