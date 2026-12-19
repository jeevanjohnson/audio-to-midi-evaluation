"""The list of experiment phases the GUI shows, and how to tell each one's status.

Owns: each phase's title, short description, run command (if the code exists yet),
and a status check based on the files that phase writes. Adding a phase to the GUI
means adding a Phase entry here; the GUI reads nothing else to build its sidebar.
"""

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
# Phases run with the same interpreter as the GUI, so they see the same installed packages.
PYTHON = sys.executable

SMOKE_DIR = REPO_ROOT / "data" / "renders" / "smoke"
SMOKE_REPORT = SMOKE_DIR / "smoke_report.json"
RESULTS_DIR = REPO_ROOT / "results"

STATUS_NOT_BUILT = "not built"
STATUS_READY = "ready to run"
STATUS_PASSED = "passed"
STATUS_FAILED = "failed"


@dataclass
class Phase:
    key: str
    title: str
    summary: str
    # Each command is run in order from the repository root.
    commands: list[list[str]] = field(default_factory=list)
    status: Callable[[], str] = lambda: STATUS_NOT_BUILT
    # Shown for phases whose code does not exist yet.
    needs: str = ""


def read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def smoke_status() -> str:
    report = read_json(SMOKE_REPORT)
    # Reports written before the "passed" field existed count as not yet run.
    if report is None or "passed" not in report:
        return STATUS_READY
    return STATUS_PASSED if report["passed"] else STATUS_FAILED


def pilot_status() -> str:
    finished = list(RESULTS_DIR.glob("pilot_*/summary_accuracy.csv"))
    return STATUS_PASSED if finished else STATUS_READY


PHASES: list[Phase] = [
    Phase(
        key="phase0",
        title="Phase 0 — Environment",
        summary=(
            "Checks the toolchain on one small score: score → reference MIDI → one rendered stem "
            "per instrument → mix → six Demucs stems. Passes when stem timing matches the "
            "reference MIDI and each instrument kept its own sound."
        ),
        commands=[
            [str(PYTHON), "scripts/make_smoke_score.py"],
            [str(PYTHON), "-m", "scripts.phase0_smoke"],
        ],
        status=smoke_status,
    ),
    Phase(
        key="pilot",
        title="Pilot — Pretrained models on BabySlakh",
        summary=(
            "Runs pretrained transcribers (basic-pitch, MT3, YourMT3+) end-to-end on the mix, "
            "after Demucs separation, and on clean stems (upper bound), on 30 s excerpts of the "
            "20 BabySlakh songs. Writes accuracy and compute summaries to results/pilot_*/."
        ),
        commands=[[str(PYTHON), "-m", "scripts.run_pilot"]],
        status=pilot_status,
    ),
    Phase(
        key="phase1",
        title="Phase 1 — Dataset",
        summary=(
            "Split songs into train / validation / test first, then export MIDI, render stems "
            "and mixes, and run Demucs on every mix."
        ),
        needs="A source of multi-instrument MuseScore scores.",
    ),
    Phase(
        key="phase2",
        title="Phase 2 — Evaluation",
        summary=(
            "Note-level precision / recall / F1: onset within 50 ms, and onset + offset within "
            "max(50 ms, 20% of note length), with and without instrument labels."
        ),
        needs="Dataset from Phase 1 to test against.",
    ),
    Phase(
        key="phase3",
        title="Phase 3 — Profiling",
        summary="Time, peak RAM, peak GPU memory, and average CPU / GPU use for a full run.",
        needs="An NVIDIA GPU machine so both approaches are measured on the same hardware.",
    ),
    Phase(
        key="phase4",
        title="Phase 4 — Training",
        summary=(
            "Fine-tune the end-to-end model on mixes and per-stem copies on clean and "
            "Demucs-separated stems, with equal tuning budgets; pick checkpoints by validation F1."
        ),
        needs=(
            "Confirmation that the NVIDIA Omni model can be fine-tuned to output note events, "
            "and an NVIDIA GPU machine."
        ),
    ),
    Phase(
        key="phase5",
        title="Phase 5 — Main comparison",
        summary="Run both approaches on the same test split; report accuracy and compute tables.",
        needs="Trained models from Phase 4.",
    ),
    Phase(
        key="phase6",
        title="Phase 6 — Robustness",
        summary=(
            "Re-render test songs with other instruments and effects (reverb, distortion, amp "
            "settings), keeping notes and timing fixed; report each setting separately."
        ),
        needs="Trained models from Phase 4.",
    ),
    Phase(
        key="phase7",
        title="Phase 7 — Real recordings",
        summary="Test generalization on real recordings with performance-aligned MIDI.",
        needs="Trained models and a real-recording dataset.",
    ),
]
