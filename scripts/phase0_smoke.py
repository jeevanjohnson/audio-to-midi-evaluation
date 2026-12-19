"""Phase 0 smoke test: score -> reference MIDI -> per-instrument stems -> mix -> Demucs stems.

Usage:
    python -m scripts.phase0_smoke [score_path] [--output-dir DIR]

Defaults to tests/fixtures/smoke_score.musicxml and writes to data/renders/smoke/.
Prints a short report and exits non-zero if any alignment check fails.
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pretty_midi
import torch

from src.data import musescore
from src.data.stems import read_audio, render_song
from src.separation import demucs_runner

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCORE = REPO_ROOT / "tests" / "fixtures" / "smoke_score.musicxml"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "renders" / "smoke"

# Rendered audio is allowed to run a few seconds past the last note (release tails).
MAX_TAIL_SECONDS = 4.0
# The first audible sound must start within this many seconds of the first reference note.
MAX_FIRST_ONSET_ERROR_SECONDS = 0.05
SILENCE_THRESHOLD = 1e-3


def first_sound_time(audio: np.ndarray, sample_rate: int) -> float:
    loud = np.flatnonzero(np.abs(audio).max(axis=1) > SILENCE_THRESHOLD)
    return float(loud[0]) / sample_rate if loud.size else float("nan")


def check_stem_alignment(stems, reference: pretty_midi.PrettyMIDI) -> list[dict]:
    """Compare each rendered stem's timing with its reference notes."""
    rows = []
    for stem in stems:
        midi = pretty_midi.PrettyMIDI(str(stem.midi_path))
        notes = midi.instruments[0].notes
        first_note = min(note.start for note in notes)
        last_note_end = max(note.end for note in notes)

        audio, sample_rate = read_audio(stem.audio_path)
        duration = audio.shape[0] / sample_rate
        onset_error = abs(first_sound_time(audio, sample_rate) - first_note)

        rows.append(
            {
                "stem": stem.name,
                "program": int(stem.program),
                "notes": len(notes),
                "first_note_s": round(first_note, 3),
                "first_sound_s": round(first_sound_time(audio, sample_rate), 3),
                "audio_s": round(duration, 3),
                "reference_end_s": round(last_note_end, 3),
                "onset_ok": bool(onset_error <= MAX_FIRST_ONSET_ERROR_SECONDS),
                "length_ok": bool(last_note_end <= duration <= last_note_end + MAX_TAIL_SECONDS),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score", nargs="?", type=Path, default=DEFAULT_SCORE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    started = time.perf_counter()
    reference_midi = musescore.convert(args.score, args.output_dir / "reference.mid")
    reference = pretty_midi.PrettyMIDI(str(reference_midi))

    stems, mix_path = render_song(reference_midi, args.output_dir)
    alignment = check_stem_alignment(stems, reference)
    render_seconds = time.perf_counter() - started

    separation_started = time.perf_counter()
    separated = demucs_runner.separate(mix_path, args.output_dir / "demucs")
    separation_seconds = time.perf_counter() - separation_started

    report = {
        "environment": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "musescore": musescore.musescore_version(),
        },
        "score": str(args.score),
        "reference_instruments": len(reference.instruments),
        "stems": alignment,
        "mix": str(mix_path),
        "demucs_sources": sorted(separated),
        "render_seconds": round(render_seconds, 1),
        "demucs_seconds": round(separation_seconds, 1),
    }
    report_path = args.output_dir / "smoke_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

    # The smoke score uses a different instrument per part. If every stem shares one program,
    # MuseScore fell back to its default instrument and the stems are not what the score asked for.
    programs_distinct = len({row["program"] for row in alignment}) == len(alignment)
    all_ok = (
        all(row["onset_ok"] and row["length_ok"] for row in alignment)
        and programs_distinct
        and len(separated) == 6
    )
    report["programs_distinct"] = programs_distinct
    report["passed"] = all_ok
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
