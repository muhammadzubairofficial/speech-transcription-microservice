# src/pipeline/loader.py
import ffmpeg
import numpy as np
import io
import soundfile as sf
from loguru import logger

def decode_audio_bytes(data: bytes, target_sr: int = 16000):
    """
    Decode arbitrary audio bytes to a mono numpy float32 array at target_sr.
    Uses ffmpeg to convert to WAV pipe, then soundfile to read.
    """
    try:
        out, _ = (
            ffmpeg
            .input("pipe:0")
            .output("pipe:1", format="wav", ac=1, ar=target_sr)
            .run(input=data, capture_stdout=True, capture_stderr=True)
        )
    except ffmpeg.Error as e:
        logger.error(f"ffmpeg error: {e.stderr.decode() if hasattr(e, 'stderr') else e}")
        raise

    audio, sr = sf.read(io.BytesIO(out), dtype='float32')
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio.astype("float32"), sr
