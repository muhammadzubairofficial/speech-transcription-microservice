# tests/test_pipeline.py
import pytest
from src.pipeline.loader import decode_audio_bytes
from src.pipeline.vad import extract_voiced_segments
import numpy as np
import soundfile as sf
import os

def test_loader_and_vad():
    path = "sample_audio/sample_clean.wav"
    if not os.path.exists(path):
        pytest.skip("Sample audio not present.")
    with open(path, "rb") as fh:
        data = fh.read()
    audio, sr = decode_audio_bytes(data, target_sr=16000)
    assert audio is not None
    segments = extract_voiced_segments(audio, sr)
    assert isinstance(segments, list)
    assert len(segments) >= 1
