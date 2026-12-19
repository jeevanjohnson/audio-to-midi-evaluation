"""Run a phase's commands as subprocesses and save their output to a log file.

Inputs: a list of commands. Output: lines of output as they arrive, plus
experiments/logs/<phase>_<timestamp>.log. The GUI calls run_commands and displays each line.
"""

import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Iterator

from src.gui.phases import REPO_ROOT

LOG_DIR = REPO_ROOT / "experiments" / "logs"


def new_log_path(phase_key: str) -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return LOG_DIR / f"{phase_key}_{stamp}.log"


def run_commands(commands: list[list[str]], log_path: Path) -> Iterator[str]:
    """Run commands one after another, yielding each output line.

    Stops at the first command that fails. The last line yielded is always a
    summary of the form "[exit N]".
    """
    environment = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "PYTHONWARNINGS": "ignore",
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
    }
    exit_code = 0

    with log_path.open("w", encoding="utf-8") as log:
        for command in commands:
            header = f"$ {' '.join(command)}"
            log.write(header + "\n")
            yield header

            process = subprocess.Popen(
                command,
                cwd=REPO_ROOT,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            for line in process.stdout:
                line = line.rstrip()
                log.write(line + "\n")
                yield line

            exit_code = process.wait()
            if exit_code != 0:
                break

        summary = f"[exit {exit_code}]"
        log.write(summary + "\n")
        yield summary
