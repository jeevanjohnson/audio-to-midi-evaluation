"""Run the six-source Hybrid Transformer Demucs model (htdemucs_6s) on a mix.

Inputs: a mix WAV. Outputs: one WAV per source (vocals, drums, bass, guitar, piano, other).
"""

from pathlib import Path

import soundfile
import torch
from demucs.apply import apply_model
from demucs.audio import convert_audio
from demucs.pretrained import get_model

MODEL_NAME = "htdemucs_6s"


def load_model(device: str = "cpu"):
    model = get_model(MODEL_NAME)
    model.to(device)
    model.eval()
    return model


def separate(mix_path: Path, output_dir: Path, model=None, device: str = "cpu") -> dict[str, Path]:
    """Separate mix_path into model.sources and write each to output_dir/<source>.wav."""
    model = model or load_model(device)

    audio, sample_rate = soundfile.read(str(mix_path), dtype="float32", always_2d=True)
    waveform = torch.from_numpy(audio.T)
    waveform = convert_audio(waveform, sample_rate, model.samplerate, model.audio_channels)

    # Demucs expects (batch, channels, samples).
    with torch.no_grad():
        sources = apply_model(model, waveform.unsqueeze(0), device=device, progress=False)[0]

    output_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, source in zip(model.sources, sources):
        path = output_dir / f"{name}.wav"
        soundfile.write(str(path), source.cpu().numpy().T, model.samplerate)
        written[name] = path
    return written
