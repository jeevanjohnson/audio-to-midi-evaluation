"""Download held-out Slakh2100 test songs and convert them to the BabySlakh layout.

Usage:
    python -m scripts.fetch_slakh_test [--count 20] [--seed 0]

Picks songs that are in the test split of both Slakh2100-redux and
Slakh2100-split2, so no pretrained Slakh model has trained on them.
Writes datasets/slakh_test_16k/<Track>/ with 16 kHz mono WAV stems and mix,
the MIDI folder and metadata.yaml, like datasets/babyslakh_16k.
"""

import argparse
import json
import random
import shutil
import urllib.request
from pathlib import Path

import librosa
import numpy as np
import soundfile

from src import paths

SPLITS_URL: str = "https://raw.githubusercontent.com/ethman/slakh-utils/master/splits"
# Per-file mirror of the official Zenodo release (record 4599666).
# Pinned so every download gets the same files.
MIRROR_REPO: str = "J1mmymm/MIMuT_Data_v2"
MIRROR_REVISION: str = "3a62b3a1c8bb263a6a6ac37559070339ddb81080"
MIRROR_FOLDER: str = "data/Slakh2100_redux/test"

FIRST_TEST_TRACK: int = 1876
LAST_TRACK: int = 2100
# Same song as Track01954 from a different Lakh MIDI file: 94% of the
# notes in the 30-60 s excerpt are equal. Slakh's duplicate list misses it.
NEAR_DUPLICATES: tuple[str, ...] = ("Track02029",)
SAMPLE_RATE: int = 16000
OUTPUT_NAME: str = "slakh_test_16k"


def read_split_file(name: str, folder: Path) -> dict[str, dict | None]:
    path = folder / name
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{SPLITS_URL}/{name}", path)
    return json.loads(path.read_text(encoding="utf-8"))


def action_of(split: dict[str, dict | None], track: str) -> str | None:
    return (split.get(track) or {}).get("action")


def held_out_tracks(meta_dir: Path) -> list[str]:
    """Original test tracks that redux keeps and split2 does not move."""
    redux = read_split_file("redux.json", meta_dir)
    split2 = read_split_file("splits_v2.json", meta_dir)
    tracks = [f"Track{number:05d}" for number in range(FIRST_TEST_TRACK, LAST_TRACK + 1)]
    return [
        track
        for track in tracks
        if action_of(redux, track) != "omit"
        and action_of(split2, track) != "move"
        and track not in NEAR_DUPLICATES
    ]


def pick(tracks: list[str], count: int, seed: int) -> list[str]:
    return sorted(random.Random(seed).sample(tracks, count))


def download(tracks: list[str], raw_dir: Path) -> Path:
    # Imported here: Hugging Face reads HF_HOME once, at import time.
    from huggingface_hub import snapshot_download

    patterns = [f"{MIRROR_FOLDER}/{track}/**" for track in tracks]
    snapshot_download(
        MIRROR_REPO,
        repo_type="dataset",
        revision=MIRROR_REVISION,
        allow_patterns=patterns,
        local_dir=raw_dir,
    )
    return raw_dir / MIRROR_FOLDER


def write_16k_wav(source: Path, target: Path) -> None:
    audio, _ = librosa.load(str(source), sr=SAMPLE_RATE, mono=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(str(target), np.clip(audio, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")


def convert_track(source_dir: Path, target_dir: Path) -> None:
    shutil.copytree(source_dir / "MIDI", target_dir / "MIDI", dirs_exist_ok=True)
    for name in ("metadata.yaml", "all_src.mid"):
        shutil.copy2(source_dir / name, target_dir / name)
    write_16k_wav(source_dir / "mix.flac", target_dir / "mix.wav")
    for stem in sorted((source_dir / "stems").glob("*.flac")):
        write_16k_wav(stem, target_dir / "stems" / f"{stem.stem}.wav")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    paths.point_model_caches_at_work_dir()

    datasets = paths.datasets_dir()
    tracks = pick(held_out_tracks(datasets / "slakh_meta"), args.count, args.seed)
    print("Tracks:", " ".join(tracks), flush=True)
    raw_tracks = download(tracks, datasets / "slakh_redux_raw")
    output = datasets / OUTPUT_NAME
    if output.exists():
        shutil.rmtree(output)
    for track in tracks:
        convert_track(raw_tracks / track, output / track)
        print(f"  converted {track}", flush=True)
    (output / "tracks.json").write_text(
        json.dumps({"seed": args.seed, "mirror_revision": MIRROR_REVISION, "tracks": tracks}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
