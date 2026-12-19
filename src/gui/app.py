"""Streamlit GUI for following and running the experiment phases.

Run:  .venv/Scripts/streamlit run src/gui/app.py

Flow: the sidebar lists phases from src/gui/phases.py with their status → the selected
phase's page shows its description, a Run button (src/gui/runner.py streams the output
and saves a log), and that phase's results read from the files it wrote.
"""

import sys
from pathlib import Path

# Streamlit puts this file's folder on sys.path, not the repository root that `src` lives in.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from src.gui.phases import (
    PHASES,
    SMOKE_DIR,
    SMOKE_REPORT,
    STATUS_FAILED,
    STATUS_NOT_BUILT,
    STATUS_PASSED,
    STATUS_READY,
    Phase,
    read_json,
    smoke_status,
)
from src.gui.runner import LOG_DIR, new_log_path, run_commands

STATUS_ICONS = {
    STATUS_PASSED: "✅",
    STATUS_FAILED: "❌",
    STATUS_NOT_BUILT: "⬜",
}
READY_ICON = "▶️"
LOG_LINES_SHOWN = 40


def status_label(phase: Phase) -> str:
    status = phase.status()
    return f"{STATUS_ICONS.get(status, READY_ICON)} {phase.title}"


def render_run_section(phase: Phase) -> None:
    if not phase.commands:
        st.info(f"Not built yet. Needs: {phase.needs}")
        return

    if st.button(f"Run {phase.title.split(' — ')[0]}", type="primary"):
        log_path = new_log_path(phase.key)
        output_box = st.empty()
        lines: list[str] = []
        with st.spinner("Running…"):
            for line in run_commands(phase.commands, log_path):
                lines.append(line)
                output_box.code("\n".join(lines[-LOG_LINES_SHOWN:]), language="text")

        if lines[-1] == "[exit 0]":
            st.success(f"Finished. Log saved to {log_path.relative_to(LOG_DIR.parents[1])}")
        else:
            st.error(f"Failed ({lines[-1]}). Full log: {log_path.relative_to(LOG_DIR.parents[1])}")


def render_phase0_results() -> None:
    report = read_json(SMOKE_REPORT)
    if report is None:
        st.caption("No results yet. Run the phase to create them.")
        return

    st.subheader("Last run")
    columns = st.columns(3)
    result_labels = {STATUS_PASSED: "PASS", STATUS_FAILED: "FAIL", STATUS_READY: "not checked"}
    columns[0].metric("Result", result_labels[smoke_status()])
    columns[1].metric("Render time", f"{report['render_seconds']} s")
    columns[2].metric("Demucs time", f"{report['demucs_seconds']} s")

    st.markdown("**Rendered stems vs. reference MIDI**")
    st.dataframe(pd.DataFrame(report["stems"]), hide_index=True, width="stretch")

    st.markdown("**Listen**")
    mix_column, stems_column, demucs_column = st.columns(3)
    with mix_column:
        st.caption("Mix")
        render_audio(SMOKE_DIR / "mix.wav")
    with stems_column:
        st.caption("Rendered stems (reference)")
        for path in sorted((SMOKE_DIR / "stems").glob("*.wav")):
            st.text(path.stem)
            render_audio(path)
    with demucs_column:
        st.caption("Demucs separated stems")
        for path in sorted((SMOKE_DIR / "demucs").glob("*.wav")):
            st.text(path.stem)
            render_audio(path)

    with st.expander("Environment"):
        st.json(report["environment"])


def render_audio(path: Path) -> None:
    if path.exists():
        st.audio(path.read_bytes(), format="audio/wav")
    else:
        st.caption(f"missing: {path.name}")


RESULT_RENDERERS = {
    "phase0": render_phase0_results,
}


def render_overview() -> None:
    st.title("Audio-to-MIDI evaluation")
    st.write(
        "End-to-end vs. source-separated multitrack transcription. "
        "Pick a phase in the sidebar to run it or see its results."
    )
    rows = [{"Phase": phase.title, "Status": phase.status(), "Needs": phase.needs} for phase in PHASES]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def render_phase(phase: Phase) -> None:
    st.title(phase.title)
    st.write(phase.summary)
    render_run_section(phase)
    renderer = RESULT_RENDERERS.get(phase.key)
    if renderer:
        renderer()


def main() -> None:
    st.set_page_config(page_title="Audio-to-MIDI Experiments", page_icon="🎼", layout="wide")

    pages = ["Overview"] + [phase.key for phase in PHASES]
    labels = {"Overview": "🏠 Overview"} | {phase.key: status_label(phase) for phase in PHASES}
    choice = st.sidebar.radio("Phases", pages, format_func=labels.get)

    if choice == "Overview":
        render_overview()
    else:
        render_phase(next(phase for phase in PHASES if phase.key == choice))


main()
