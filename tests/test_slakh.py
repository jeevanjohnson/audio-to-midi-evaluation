from pathlib import Path

import numpy as np
import pretty_midi
import soundfile
import yaml

from src.data.slakh import load_song

WRITTEN_PITCH: int = 48


def write_stem(song_dir: Path, stem_id: str, program: int) -> None:
    midi = pretty_midi.PrettyMIDI()
    track = pretty_midi.Instrument(program=program)
    track.notes.append(pretty_midi.Note(100, WRITTEN_PITCH, 0.0, 1.0))
    midi.instruments.append(track)
    (song_dir / "MIDI").mkdir(parents=True, exist_ok=True)
    (song_dir / "stems").mkdir(parents=True, exist_ok=True)
    midi.write(str(song_dir / "MIDI" / f"{stem_id}.mid"))
    soundfile.write(str(song_dir / "stems" / f"{stem_id}.wav"), np.zeros(1600), 16000)


def write_song(song_dir: Path, bass_sound: str) -> None:
    stems = {"S00": 33, "S01": 0}
    for stem_id, program in stems.items():
        write_stem(song_dir, stem_id, program)
    metadata = {
        "stems": {
            stem_id: {"program_num": program, "is_drum": False, "plugin_name": bass_sound}
            for stem_id, program in stems.items()
        }
    }
    (song_dir / "metadata.yaml").write_text(yaml.safe_dump(metadata), encoding="utf-8")


def reference_pitches(tmp_path: Path, bass_sound: str = "scarbee_mm_bass.nkm") -> dict[str, int]:
    write_song(tmp_path, bass_sound)
    notes = load_song(tmp_path).reference_notes()
    return {note.instrument: note.pitch for note in notes}


def test_bass_reference_is_one_octave_below_its_midi(tmp_path: Path) -> None:
    assert reference_pitches(tmp_path)["bass"] == WRITTEN_PITCH - 12


def test_slap_bass_reference_keeps_its_midi_pitch(tmp_path: Path) -> None:
    pitches = reference_pitches(tmp_path, "scarbee_jay_bass_slap_both.nkm")
    assert pitches["bass"] == WRITTEN_PITCH


def test_other_classes_keep_their_midi_pitch(tmp_path: Path) -> None:
    assert reference_pitches(tmp_path)["piano"] == WRITTEN_PITCH
