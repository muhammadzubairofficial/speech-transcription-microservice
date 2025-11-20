# src/pipeline/vad.py
import webrtcvad
import numpy as np
import math
from loguru import logger
from typing import List, Tuple

# VAD operates on 16-bit PCM 16k mono
def frame_generator(frame_duration_ms, audio, sample_rate):
    n = int(sample_rate * (frame_duration_ms / 1000.0))
    offset = 0
    while offset + n < len(audio):
        yield audio[offset:offset+n]
        offset += n

def pcm16_from_float32(x):
    # clip and convert
    x = np.clip(x, -1.0, 1.0)
    return (x * 32767.0).astype('int16').tobytes()

def extract_voiced_segments(audio: np.ndarray, sample_rate: int, aggressiveness: int = 2):
    """
    Returns a list of segments: each entry is (start_sec, end_sec, numpy_array)
    """
    vad = webrtcvad.Vad(aggressiveness)
    frame_ms = 30
    frame_len = int(sample_rate * (frame_ms / 1000.0))
    voiced_frames = []
    offsets = []
    # Slide window
    frames = list(frame_generator(frame_ms, audio, sample_rate))
    is_voiced = []
    for i, f in enumerate(frames):
        pcm = pcm16_from_float32(f)
        try:
            voiced = vad.is_speech(pcm, sample_rate)
        except Exception:
            voiced = False
        is_voiced.append(voiced)
    # Merge consecutive voiced frames into segments
    segments = []
    current = None
    for i, voiced in enumerate(is_voiced):
        t_start = i * frame_len / sample_rate
        t_end = (i+1) * frame_len / sample_rate
        if voiced:
            if current is None:
                current = [t_start, t_end]
            else:
                current[1] = t_end
        else:
            if current is not None:
                segments.append(tuple(current))
                current = None
    if current is not None:
        segments.append(tuple(current))
    # Convert to actual numpy slices
    result = []
    for (s,e) in segments:
        s_idx = int(round(s * sample_rate))
        e_idx = int(round(e * sample_rate))
        segment_audio = audio[s_idx:e_idx]
        result.append({"start": float(s), "end": float(e), "audio": segment_audio})
    if not result:
        # If VAD returned nothing, return entire audio as single segment
        result = [{"start": 0.0, "end": float(len(audio)/sample_rate), "audio": audio}]
    logger.debug(f"VAD produced {len(result)} segment(s)")
    return result
