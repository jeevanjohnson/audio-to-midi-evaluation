"""Zero-shot NVIDIA Nemotron 3 Nano Omni through NVIDIA's hosted API.

Audio is cut into short segments; each is sent with a prompt asking for
JSON note events. Replies are cached on disk by audio hash and prompt, so
re-running a song never pays for the same call twice.
"""

import base64
import re
import hashlib
import io
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import soundfile

from src import paths
from src.notes import INSTRUMENT_CLASSES, NoteEvent, shift
from src.transcribers.base import TranscriberUnavailable

API_URL: str = "https://integrate.api.nvidia.com/v1/chat/completions"
MODEL: str = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
SEGMENT_SECONDS: float = 10.0
MAX_TOKENS: int = 8192
MAX_ATTEMPTS: int = 5
REQUEST_TIMEOUT_S: int = 300
PARALLEL_REQUESTS: int = 4

PROMPT: str = f"""You are an automatic music transcription system.
Transcribe every note played in this {{seconds:.1f}} second audio clip.
Reply with ONLY a JSON array, no prose. Each element:
{{{{"instrument": one of {list(INSTRUMENT_CLASSES)},
 "pitch": MIDI note number (integer 0-127; drums: any),
 "onset": start time in seconds from the clip start,
 "offset": end time in seconds from the clip start,
 "confidence": your confidence from 0 to 1 that the note is correct}}}}
Reply [] if no notes are played."""


def wav_bytes(audio, sample_rate: int) -> bytes:
    buffer = io.BytesIO()
    soundfile.write(buffer, audio, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


FLAT_OBJECT = re.compile(r"\{[^{}]*\}")


def extract_json_array(text: str) -> list:
    start = text.find("[")
    end = text.rfind("]")
    if start < 0 or end <= start:
        raise ValueError("no JSON array in reply")
    return json.loads(text[start : end + 1])


def salvage_objects(text: str) -> list[dict]:
    """Every complete {...} object in a reply cut off before its closing ]."""
    objects = []
    for match in FLAT_OBJECT.finditer(text):
        try:
            objects.append(json.loads(match.group()))
        except json.JSONDecodeError:
            continue
    return objects


def parse_reply(text: str) -> tuple[list, bool]:
    """The reply's entries, and whether the reply was cut off and salvaged."""
    try:
        return extract_json_array(text), False
    except ValueError:
        return salvage_objects(text), True


def to_note(entry: dict, clip_seconds: float) -> NoteEvent | None:
    """A NoteEvent if the entry is well formed, else None."""
    try:
        instrument = str(entry["instrument"]).lower()
        pitch = int(round(float(entry["pitch"])))
        onset = float(entry["onset"])
        offset = float(entry["offset"])
        confidence = entry.get("confidence")
        confidence = None if confidence is None else min(1.0, max(0.0, float(confidence)))
    except (KeyError, TypeError, ValueError):
        return None
    valid = (
        instrument in INSTRUMENT_CLASSES
        and 0 <= pitch <= 127
        and 0 <= onset < offset
        and onset <= clip_seconds
    )
    return NoteEvent(instrument, pitch, onset, offset, confidence) if valid else None


class NemotronTranscriber:
    name = "nemotron"
    gives_instrument = True
    remote = True

    def __init__(self, thinking: bool = False) -> None:
        paths.load_env_file()
        self.api_key = os.environ.get("NVIDIA_API_KEY")
        if not self.api_key:
            raise TranscriberUnavailable("NVIDIA_API_KEY is not set (environment or .env).")
        self.thinking = thinking
        self.cache_dir = paths.cache_dir() / "nemotron"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.dropped_entries = 0
        self.truncated_segments = 0
        self.counter_lock = threading.Lock()

    def request_body(self, audio: bytes, seconds: float) -> dict:
        encoded = base64.b64encode(audio).decode()
        content = [
            {"type": "text", "text": PROMPT.format(seconds=seconds)},
            {"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{encoded}"}},
        ]
        return {
            "model": MODEL,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": MAX_TOKENS,
            "temperature": 0.2,
            "chat_template_kwargs": {"enable_thinking": self.thinking},
        }

    def post_with_retries(self, body: dict) -> dict:
        headers = {"Authorization": f"Bearer {self.api_key}", "Accept": "application/json"}
        for attempt in range(MAX_ATTEMPTS):
            response = requests.post(API_URL, headers=headers, json=body, timeout=REQUEST_TIMEOUT_S)
            if response.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt * 5)
                continue
            response.raise_for_status()
            return response.json()
        raise RuntimeError(f"Nemotron API kept failing: {response.status_code} {response.text[:300]}")

    def reply_text(self, audio: bytes, seconds: float) -> str:
        cache_key = hashlib.sha256(audio + PROMPT.encode() + str(self.thinking).encode()).hexdigest()
        cache_path = self.cache_dir / f"{cache_key}.json"
        if cache_path.exists():
            reply = json.loads(cache_path.read_text(encoding="utf-8"))
        else:
            reply = self.post_with_retries(self.request_body(audio, seconds))
            cache_path.write_text(json.dumps(reply), encoding="utf-8")
        return reply["choices"][0]["message"].get("content") or ""

    def transcribe_segment(self, audio, sample_rate: int) -> list[NoteEvent]:
        seconds = len(audio) / sample_rate
        text = self.reply_text(wav_bytes(audio, sample_rate), seconds)
        entries, truncated = parse_reply(text)
        if truncated:
            with self.counter_lock:
                self.truncated_segments += 1
        notes = []
        for entry in entries:
            note = to_note(entry, seconds) if isinstance(entry, dict) else None
            if note is None:
                with self.counter_lock:
                    self.dropped_entries += 1
            else:
                notes.append(note)
        return notes

    def transcribe(self, audio_path: Path) -> list[NoteEvent]:
        audio, sample_rate = soundfile.read(str(audio_path), dtype="float32")
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        segment_length = int(SEGMENT_SECONDS * sample_rate)
        starts = list(range(0, len(audio), segment_length))
        segments = [audio[start : start + segment_length] for start in starts]
        with ThreadPoolExecutor(PARALLEL_REQUESTS) as pool:
            results = pool.map(lambda segment: self.transcribe_segment(segment, sample_rate), segments)
            notes = []
            for start, segment_notes in zip(starts, results):
                notes.extend(shift(segment_notes, start / sample_rate))
        print(
            f"    nemotron so far: {self.dropped_entries} invalid notes dropped, "
            f"{self.truncated_segments} cut-off replies salvaged",
            flush=True,
        )
        return notes
