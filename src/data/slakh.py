"""Read Slakh-format songs (BabySlakh / Slakh2100): stems, their MIDI and classes.

Layout per song: metadata.yaml, mix.wav, stems/Sxx.wav, MIDI/Sxx.mid.
A stem counts when both its WAV and MIDI exist. The metadata's
audio_rendered flag is not trusted: BabySlakh marks rendered stems false.
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

from src.notes import NoteEvent, notes_from_midi, program_to_class, transpose

# Most Slakh bass sounds play one octave below the written MIDI pitch.
# Checked with pitch tracking and with oracle YourMT3+ bass F1 per song
# on BabySlakh and the held-out test songs (39 songs with bass).
BASS_MIDI_SHIFT_SEMITONES: int = -12
# The slap bass sound is the exception found: it plays at the written pitch.
BASS_SOUNDS_AT_WRITTEN_PITCH: tuple[str, ...] = ("scarbee_jay_bass_slap_both.nkm",)


@dataclass(frozen=True)
class SlakhStem:
    stem_id: str
    instrument: str
    sound: str
    audio_path: Path
    midi_path: Path


@dataclass(frozen=True)
class SlakhSong:
    name: str
    mix_path: Path
    stems: tuple[SlakhStem, ...]

    def reference_notes(self) -> list[NoteEvent]:
        notes = []
        for stem in self.stems:
            notes.extend(stem_reference_notes(stem))
        return notes


def stem_reference_notes(stem: SlakhStem) -> list[NoteEvent]:
    """The notes as they sound in the stem's audio."""
    notes = notes_from_midi(stem.midi_path, stem.instrument)
    if sounds_an_octave_low(stem):
        return transpose(notes, BASS_MIDI_SHIFT_SEMITONES)
    return notes


def sounds_an_octave_low(stem: SlakhStem) -> bool:
    return stem.instrument == "bass" and stem.sound not in BASS_SOUNDS_AT_WRITTEN_PITCH


def read_stem(song_dir: Path, stem_id: str, info: dict) -> SlakhStem | None:
    audio_path = song_dir / "stems" / f"{stem_id}.wav"
    midi_path = song_dir / "MIDI" / f"{stem_id}.mid"
    if not audio_path.exists() or not midi_path.exists():
        return None
    instrument = program_to_class(int(info.get("program_num", 0)), bool(info.get("is_drum")))
    sound = str(info.get("plugin_name", ""))
    return SlakhStem(stem_id, instrument, sound, audio_path, midi_path)


def load_song(song_dir: Path) -> SlakhSong:
    metadata = yaml.safe_load((song_dir / "metadata.yaml").read_text(encoding="utf-8"))
    stems = []
    for stem_id, info in sorted(metadata["stems"].items()):
        stem = read_stem(song_dir, stem_id, info)
        if stem is not None:
            stems.append(stem)
    return SlakhSong(song_dir.name, song_dir / "mix.wav", tuple(stems))


def list_songs(dataset_dir: Path) -> list[SlakhSong]:
    song_dirs = sorted(path for path in dataset_dir.iterdir() if (path / "metadata.yaml").exists())
    return [load_song(song_dir) for song_dir in song_dirs]
