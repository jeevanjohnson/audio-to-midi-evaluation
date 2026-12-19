"""Build per-instrument stems and the full mix from a reference MIDI file.

Owns: splitting reference MIDI into one file per instrument, rendering each through
MuseScore, and summing the rendered stems into a mix that stays sample-aligned with them.
Inputs: a reference MIDI file. Outputs: stem WAVs, mix WAV, and the per-instrument MIDI files.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile

from src.data import musescore


@dataclass
class RenderedStem:
    name: str
    program: int
    is_drum: bool
    midi_path: Path
    audio_path: Path


def safe_name(index: int, instrument: pretty_midi.Instrument) -> str:
    label = instrument.name.strip() or pretty_midi.program_to_instrument_name(instrument.program)
    cleaned = "".join(char if char.isalnum() else "_" for char in label).strip("_").lower()
    return f"{index:02d}_{cleaned}"


def split_by_instrument(reference_midi: Path, output_dir: Path) -> list[tuple[str, pretty_midi.Instrument, Path]]:
    """Write one MIDI file per instrument track, keeping the reference tempo map.

    Each file keeps the original timing, so a stem rendered from it lines up with the reference.
    """
    reference = pretty_midi.PrettyMIDI(str(reference_midi))
    output_dir.mkdir(parents=True, exist_ok=True)
    split_files = []

    for index, instrument in enumerate(reference.instruments):
        if not instrument.notes:
            continue
        single = pretty_midi.PrettyMIDI(str(reference_midi))
        single.instruments = [single.instruments[index]]
        name = safe_name(index, instrument)
        path = output_dir / f"{name}.mid"
        single.write(str(path))
        split_files.append((name, instrument, path))

    return split_files


def read_audio(path: Path) -> tuple[np.ndarray, int]:
    """Read audio as (samples, channels) float32."""
    audio, sample_rate = soundfile.read(str(path), dtype="float32", always_2d=True)
    return audio, sample_rate


def mix_stems(stem_paths: list[Path], mix_path: Path) -> Path:
    """Sum stems sample by sample (padding shorter ones with silence) and write the mix.

    The mix is scaled down only if it would clip, and the same scale is not applied
    to the stems, so stem and mix loudness differ by at most that factor.
    """
    stems = [read_audio(path) for path in stem_paths]
    sample_rates = {rate for _, rate in stems}
    if len(sample_rates) != 1:
        raise ValueError(f"Stems have different sample rates: {sample_rates}")

    length = max(audio.shape[0] for audio, _ in stems)
    channels = max(audio.shape[1] for audio, _ in stems)
    mix = np.zeros((length, channels), dtype=np.float32)
    for audio, _ in stems:
        mix[: audio.shape[0], : audio.shape[1]] += audio

    peak = float(np.abs(mix).max())
    if peak > 1.0:
        mix /= peak

    soundfile.write(str(mix_path), mix, sample_rates.pop())
    return mix_path


def render_song(reference_midi: Path, output_dir: Path) -> tuple[list[RenderedStem], Path]:
    """Render every instrument of reference_midi to its own stem, then mix them."""
    split_files = split_by_instrument(reference_midi, output_dir / "stem_midi")
    stems = []

    for name, instrument, midi_path in split_files:
        audio_path = musescore.convert(midi_path, output_dir / "stems" / f"{name}.wav")
        stems.append(
            RenderedStem(
                name=name,
                program=instrument.program,
                is_drum=instrument.is_drum,
                midi_path=midi_path,
                audio_path=audio_path,
            )
        )

    mix_path = mix_stems([stem.audio_path for stem in stems], output_dir / "mix.wav")
    return stems, mix_path
