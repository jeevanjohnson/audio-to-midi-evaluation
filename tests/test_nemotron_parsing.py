import pytest

from src.notes import NoteEvent
from src.transcribers.nemotron_api import extract_json_array, parse_reply, to_note


def test_json_array_found_inside_prose_and_fences() -> None:
    text = 'Here you go:\n```json\n[{"pitch": 60}]\n```'
    assert extract_json_array(text) == [{"pitch": 60}]


def test_reply_without_array_is_rejected() -> None:
    with pytest.raises(ValueError):
        extract_json_array("I cannot transcribe this.")


def test_valid_entry_becomes_note() -> None:
    entry = {"instrument": "Piano", "pitch": 60.2, "onset": 0.5, "offset": 1.0, "confidence": 1.4}
    assert to_note(entry, clip_seconds=10.0) == NoteEvent("piano", 60, 0.5, 1.0, 1.0)


@pytest.mark.parametrize(
    "entry",
    [
        {"instrument": "kazoo", "pitch": 60, "onset": 0.0, "offset": 1.0},
        {"instrument": "piano", "pitch": 200, "onset": 0.0, "offset": 1.0},
        {"instrument": "piano", "pitch": 60, "onset": 2.0, "offset": 1.0},
        {"instrument": "piano", "pitch": "C4", "onset": 0.0, "offset": 1.0},
        {"pitch": 60, "onset": 0.0, "offset": 1.0},
    ],
)
def test_invalid_entries_are_dropped(entry: dict) -> None:
    assert to_note(entry, clip_seconds=10.0) is None


def test_cut_off_reply_keeps_complete_objects() -> None:
    text = '[{"pitch": 60}, {"pitch": 62}, {"pitch": 6'
    assert parse_reply(text) == ([{"pitch": 60}, {"pitch": 62}], True)


def test_complete_reply_is_not_marked_cut_off() -> None:
    assert parse_reply('[{"pitch": 60}]') == ([{"pitch": 60}], False)
