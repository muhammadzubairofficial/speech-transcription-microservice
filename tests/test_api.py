# tests/test_api.py
import pytest
from fastapi.testclient import TestClient
from src.main import create_app
import os

client = TestClient(create_app())

def test_docs_available():
    r = client.get("/docs")
    assert r.status_code == 200

def test_transcribe_small_file():
    path = "sample_audio/sample_clean.wav"
    if not os.path.exists(path):
        pytest.skip("Sample audio not present. Run generate_sample_audio.py first.")
    with open(path, "rb") as fh:
        r = client.post("/v1/transcribe", files={"file": ("sample_clean.wav", fh, "audio/wav")})
    assert r.status_code == 200
    j = r.json()
    assert "request_id" in j
    assert "text" in j
    assert "segments" in j
