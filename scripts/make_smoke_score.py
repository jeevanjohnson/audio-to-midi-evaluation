"""Write a tiny three-instrument MusicXML score used to smoke-test the pipeline.

Output: tests/fixtures/smoke_score.musicxml (piano, electric bass, guitar; 4 bars of 4/4).
The music is deliberately simple; it only needs distinct instruments with known notes.
"""

from pathlib import Path

OUTPUT_PATH = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "smoke_score.musicxml"

DIVISIONS_PER_QUARTER = 1

# Each part: (part id, display name, MIDI program 1-128, MusicXML instrument-sound, clef sign,
# clef line, bars). MuseScore picks the instrument from instrument-sound, not midi-program alone.
# A bar is a list of (notes, quarter-length) events; notes are (step, alter, octave) tuples,
# and more than one note in an event forms a chord.
PARTS: list[tuple[str, str, int, str, str, int, list[list[tuple[list[tuple[str, int, int]], int]]]]] = [
    (
        "P1", "Piano", 1, "keyboard.piano", "G", 2,
        [
            [([("C", 0, 4), ("E", 0, 4), ("G", 0, 4)], 4)],
            [([("A", 0, 3), ("C", 0, 4), ("E", 0, 4)], 4)],
            [([("F", 0, 3), ("A", 0, 3), ("C", 0, 4)], 4)],
            [([("G", 0, 3), ("B", 0, 3), ("D", 0, 4)], 4)],
        ],
    ),
    (
        "P2", "Electric Bass", 34, "pluck.bass.electric", "F", 4,
        [
            [([("C", 0, 2)], 2), ([("G", 0, 2)], 2)],
            [([("A", 0, 1)], 2), ([("E", 0, 2)], 2)],
            [([("F", 0, 1)], 2), ([("C", 0, 2)], 2)],
            [([("G", 0, 1)], 2), ([("D", 0, 2)], 2)],
        ],
    ),
    (
        "P3", "Acoustic Guitar", 26, "pluck.guitar.steel", "G", 2,
        [
            [([("E", 0, 5)], 1), ([("D", 0, 5)], 1), ([("C", 0, 5)], 1), ([("D", 0, 5)], 1)],
            [([("E", 0, 5)], 1), ([("E", 0, 5)], 1), ([("E", 0, 5)], 2)],
            [([("D", 0, 5)], 1), ([("D", 0, 5)], 1), ([("D", 0, 5)], 2)],
            [([("E", 0, 5)], 1), ([("G", 0, 5)], 1), ([("G", 0, 5)], 2)],
        ],
    ),
]

NOTE_TYPES = {1: "quarter", 2: "half", 4: "whole"}


def note_xml(step: str, alter: int, octave: int, quarters: int, is_chord_member: bool) -> str:
    chord_tag = "<chord/>" if is_chord_member else ""
    alter_tag = f"<alter>{alter}</alter>" if alter else ""
    return (
        f"<note>{chord_tag}"
        f"<pitch><step>{step}</step>{alter_tag}<octave>{octave}</octave></pitch>"
        f"<duration>{quarters * DIVISIONS_PER_QUARTER}</duration>"
        f"<type>{NOTE_TYPES[quarters]}</type></note>"
    )


def part_xml(part_id: str, clef_sign: str, clef_line: int, bars: list) -> str:
    measures = []
    for bar_index, bar in enumerate(bars, start=1):
        attributes = ""
        if bar_index == 1:
            attributes = (
                f"<attributes><divisions>{DIVISIONS_PER_QUARTER}</divisions>"
                "<time><beats>4</beats><beat-type>4</beat-type></time>"
                f"<clef><sign>{clef_sign}</sign><line>{clef_line}</line></clef></attributes>"
                '<sound tempo="100"/>'
            )
        notes = []
        for pitches, quarters in bar:
            for index, (step, alter, octave) in enumerate(pitches):
                notes.append(note_xml(step, alter, octave, quarters, is_chord_member=index > 0))
        measures.append(f'<measure number="{bar_index}">{attributes}{"".join(notes)}</measure>')
    return f'<part id="{part_id}">{"".join(measures)}</part>'


def score_xml() -> str:
    part_list = "".join(
        f'<score-part id="{part_id}"><part-name>{name}</part-name>'
        f'<score-instrument id="{part_id}-I1"><instrument-name>{name}</instrument-name>'
        f"<instrument-sound>{sound}</instrument-sound></score-instrument>"
        f'<midi-instrument id="{part_id}-I1"><midi-channel>{channel}</midi-channel>'
        f"<midi-program>{program}</midi-program></midi-instrument>"
        "</score-part>"
        for channel, (part_id, name, program, sound, *_) in enumerate(PARTS, start=1)
    )
    parts = "".join(
        part_xml(part_id, clef_sign, clef_line, bars)
        for part_id, _, _, _, clef_sign, clef_line, bars in PARTS
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="4.0">'
        f"<part-list>{part_list}</part-list>{parts}</score-partwise>\n"
    )


if __name__ == "__main__":
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(score_xml(), encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH}")
