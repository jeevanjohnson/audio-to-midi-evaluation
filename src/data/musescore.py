"""Thin wrapper around the MuseScore 4 command line.

Owns: locating the MuseScore executable and running its file conversions.
Inputs: score files (.mscz / .musicxml) or MIDI files. Outputs: MIDI or WAV files.
The executable path can be overridden with the MUSESCORE_PATH environment variable.
"""

import os
import shutil
import subprocess
from pathlib import Path

DEFAULT_WINDOWS_PATH = Path(r"C:\Program Files\MuseScore 4\bin\MuseScore4.exe")


def find_musescore() -> Path:
    """Return the MuseScore executable, preferring MUSESCORE_PATH, then PATH, then the default install."""
    override = os.environ.get("MUSESCORE_PATH")
    if override:
        return Path(override)

    for name in ("MuseScore4", "mscore", "musescore"):
        found = shutil.which(name)
        if found:
            return Path(found)

    if DEFAULT_WINDOWS_PATH.exists():
        return DEFAULT_WINDOWS_PATH

    raise FileNotFoundError("MuseScore 4 not found. Install it or set MUSESCORE_PATH.")


def convert(input_path: Path, output_path: Path) -> Path:
    """Convert a file with MuseScore; the output format is chosen by output_path's extension."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [str(find_musescore()), "-o", str(output_path), str(input_path)]
    result = subprocess.run(command, capture_output=True, text=True)

    # MuseScore can exit 0 without writing anything, so check the file as well as the exit code.
    if result.returncode != 0 or not output_path.exists():
        raise RuntimeError(
            f"MuseScore failed converting {input_path} -> {output_path}\n{result.stderr[-2000:]}"
        )
    return output_path


def musescore_version() -> str:
    result = subprocess.run([str(find_musescore()), "--version"], capture_output=True, text=True)
    return result.stdout.strip()
