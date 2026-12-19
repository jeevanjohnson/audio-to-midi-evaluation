"""Build the audio each experiment condition feeds the systems.

A condition takes clean per-stem audio, changes the sound (reverb,
distortion, guitar amp) without touching notes or timing, and re-sums the
stems into a mix. Each stem's class decides whether an effect applies.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pedalboard
import soundfile

Audio = np.ndarray


@dataclass(frozen=True)
class ExcerptStem:
    instrument: str
    audio: Audio


def reverb(audio: Audio, sample_rate: int) -> Audio:
    board = pedalboard.Pedalboard([pedalboard.Reverb(room_size=0.8, wet_level=0.4)])
    return board(audio, sample_rate)


def distortion(audio: Audio, sample_rate: int) -> Audio:
    board = pedalboard.Pedalboard([pedalboard.Distortion(drive_db=20)])
    return board(audio, sample_rate)


def guitar_amp(audio: Audio, sample_rate: int) -> Audio:
    """Overdrive then a low-pass standing in for a speaker cabinet."""
    board = pedalboard.Pedalboard(
        [
            pedalboard.Gain(gain_db=6),
            pedalboard.Distortion(drive_db=25),
            pedalboard.LowpassFilter(cutoff_frequency_hz=4000),
        ]
    )
    return board(audio, sample_rate)


Effect = Callable[[Audio, int], Audio]


@dataclass(frozen=True)
class Condition:
    name: str
    effect: Effect | None
    applies_to: frozenset[str] | None

    def changes(self, instrument: str) -> bool:
        if self.effect is None:
            return False
        return self.applies_to is None or instrument in self.applies_to


CONDITIONS: dict[str, Condition] = {
    "clean": Condition("clean", None, None),
    "reverb": Condition("reverb", reverb, None),
    "distortion": Condition("distortion", distortion, None),
    "guitar-amp": Condition("guitar-amp", guitar_amp, frozenset({"guitar"})),
}


def read_excerpt(path: Path, start_s: float, length_s: float | None) -> tuple[Audio, int]:
    """Read a window of a WAV as float32 (channels, samples)."""
    info = soundfile.info(str(path))
    start = int(start_s * info.samplerate)
    frames = -1 if length_s is None else int(length_s * info.samplerate)
    audio, sample_rate = soundfile.read(
        str(path), start=start, frames=frames, dtype="float32", always_2d=True
    )
    return audio.T, sample_rate


def apply_condition(
    stems: list[ExcerptStem], condition: Condition, sample_rate: int
) -> list[ExcerptStem]:
    changed = []
    for stem in stems:
        audio = stem.audio
        if condition.changes(stem.instrument):
            audio = condition.effect(audio, sample_rate)[:, : stem.audio.shape[1]]
        changed.append(ExcerptStem(stem.instrument, audio.astype(np.float32)))
    return changed


def mix(stems: list[ExcerptStem]) -> Audio:
    """Sum stems sample by sample; scale down only if the sum would clip."""
    length = max(stem.audio.shape[1] for stem in stems)
    channels = max(stem.audio.shape[0] for stem in stems)
    total = np.zeros((channels, length), dtype=np.float32)
    for stem in stems:
        total[: stem.audio.shape[0], : stem.audio.shape[1]] += stem.audio
    peak = float(np.abs(total).max()) if total.size else 0.0
    return total / peak if peak > 1.0 else total


def write_wav(audio: Audio, sample_rate: int, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(str(path), audio.T, sample_rate)
    return path
