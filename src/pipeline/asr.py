import os
import uuid
import tempfile
from pathlib import Path
import soundfile as sf
import numpy as np
import whisper


# Cache models in memory
_whisper_cache = {}


def load_whisper(model_name="small"):
    if model_name not in _whisper_cache:
        _whisper_cache[model_name] = whisper.load_model(model_name)
    return _whisper_cache[model_name]


def _write_wav_windows_safe(audio: np.ndarray, sr: int) -> str:
    """
    Writes a WAV file safely on Windows (no NamedTemporaryFile).
    Returns the path to the temp file.
    """

    temp_dir = tempfile.gettempdir()
    fname = f"asr_{uuid.uuid4().hex}.wav"
    file_path = os.path.join(temp_dir, fname)

    # Ensure directory exists
    Path(temp_dir).mkdir(parents=True, exist_ok=True)

    # Write WAV
    sf.write(file_path, audio, sr)

    if not os.path.exists(file_path):
        raise RuntimeError(f"Failed to write temp WAV file: {file_path}")

    return file_path


def transcribe_audio_segments(segments, sr, model_size="small", language=None):
    """
    Segments: list of dicts {start, end, audio(np.array)}
    """

    model = load_whisper(model_size)

    all_segments = []
    full_text = []

    for seg in segments:
        audio = seg["audio"]

        # Windows-safe WAV export
        wav_path = _write_wav_windows_safe(audio, sr)

        # Transcribe
        try:
            result = model.transcribe(
                wav_path,
                language=language,
                verbose=False,
                fp16=False
            )
        finally:
            # Cleanup
            try:
                os.remove(wav_path)
            except:
                pass

        # Whisper-style segment normalization
        for s in result.get("segments", []):
            all_segments.append({
                "start": float(s["start"] + seg["start"]),
                "end": float(s["end"] + seg["start"]),
                "text": s["text"].strip()
            })

        full_text.append(result.get("text", "").strip())

    return {
        "segments": all_segments,
        "text": " ".join(full_text)
    }
