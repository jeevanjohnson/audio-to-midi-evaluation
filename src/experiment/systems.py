"""Every system the pilot can run, built only when asked for.

A system is a pipeline shape (e2e / mod / oracle) plus a transcriber.
Transcribers and Demucs are loaded once and shared between systems.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from src.notes import NoteEvent
from src.pipelines import (
    SystemInput,
    run_end_to_end,
    run_modular,
    run_modular_filtered,
    run_oracle,
)
from src.transcribers.base import Transcriber

SHAPES: tuple[str, ...] = ("e2e", "mod", "modfilter", "oracle")
TRANSCRIBER_NAMES: tuple[str, ...] = ("basicpitch", "mt3", "yourmt3", "nemotron")
# modfilter needs the transcriber's own instrument labels.
UNLABELED_TRANSCRIBERS: tuple[str, ...] = ("basicpitch",)


@dataclass(frozen=True)
class System:
    name: str
    shape: str
    transcriber: Transcriber
    run: Callable[[SystemInput], list[NoteEvent]]

    @property
    def gives_instrument(self) -> bool:
        return labels_instruments(self.name)


def labels_instruments(system_name: str) -> bool:
    shape, transcriber_name = system_name.split("-", 1)
    return shape != "e2e" or transcriber_name not in UNLABELED_TRANSCRIBERS


def can_run(shape: str, transcriber_name: str) -> bool:
    return shape != "modfilter" or transcriber_name not in UNLABELED_TRANSCRIBERS


def all_system_names() -> list[str]:
    return [
        f"{shape}-{name}"
        for name in TRANSCRIBER_NAMES
        for shape in SHAPES
        if can_run(shape, name)
    ]


def load_transcriber(name: str) -> Transcriber:
    if name == "basicpitch":
        from src.transcribers.basic_pitch_runner import BasicPitchTranscriber

        return BasicPitchTranscriber()
    if name == "mt3":
        from src.transcribers.mt3_family import mt3

        return mt3()
    if name == "yourmt3":
        from src.transcribers.mt3_family import yourmt3

        return yourmt3()
    if name == "nemotron":
        from src.transcribers.nemotron_api import NemotronTranscriber

        return NemotronTranscriber()
    raise ValueError(f"Unknown transcriber: {name}")


def load_separator() -> Callable[[Path, Path], dict[str, Path]]:
    import torch

    from src.separation import demucs_runner

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = demucs_runner.load_model(device)

    def separate(mix_path: Path, output_dir: Path) -> dict[str, Path]:
        return demucs_runner.separate(mix_path, output_dir, model=model, device=device)

    return separate


class SystemFactory:
    """Builds systems by name, caching the heavy parts (models, Demucs)."""

    def __init__(self) -> None:
        self.transcribers: dict[str, Transcriber] = {}
        self.separator: Callable[[Path, Path], dict[str, Path]] | None = None

    def transcriber(self, name: str) -> Transcriber:
        if name not in self.transcribers:
            self.transcribers[name] = load_transcriber(name)
        return self.transcribers[name]

    def separate(self, mix_path: Path, output_dir: Path) -> dict[str, Path]:
        if self.separator is None:
            self.separator = load_separator()
        return self.separator(mix_path, output_dir)

    def build(self, system_name: str) -> System:
        shape, transcriber_name = system_name.split("-", 1)
        transcriber = self.transcriber(transcriber_name)
        if shape == "e2e":
            run = lambda given: run_end_to_end(transcriber, given)
        elif shape == "mod":
            run = lambda given: run_modular(transcriber, self.separate, given)
        elif shape == "modfilter":
            run = lambda given: run_modular_filtered(transcriber, self.separate, given)
        elif shape == "oracle":
            run = lambda given: run_oracle(transcriber, given)
        else:
            raise ValueError(f"Unknown system shape: {shape}")
        return System(system_name, shape, transcriber, run)
