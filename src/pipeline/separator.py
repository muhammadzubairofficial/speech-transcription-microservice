# src/pipeline/separator.py
"""
Wrapper to run Demucs vocal separation.
We keep it simple: run model once on the whole audio (mono).
If audio is long, Demucs may be memory heavy; for very long files, use chunking.
"""
import torch
import numpy as np
from src.models.demucs_loader import get_demucs_model
from loguru import logger

def separate_vocals_with_demucs(audio: np.ndarray, sr: int):
    """
    Input: 1D numpy audio array at sample rate sr.
    Returns separated vocals (1D numpy array).
    """
    model = get_demucs_model()
    if not model:
        return None  # skip separation

    device = next(model.parameters()).device
    # Demucs expects shape (channels, samples)
    wav = torch.from_numpy(audio.copy()).float().unsqueeze(0)  # (1, N)
    wav = wav.to(device)
    # demucs apply expects a batch of wav files. use demucs API
    # We import apply_model lazily to reduce startup cost.
    try:
        from demucs.apply import apply_model
        sources = apply_model(model, wav, device=str(device))
        # typical source ordering: vocals, bass, drums, other (depends on model)
        # Keep first source
        vocals = sources[0].squeeze(0).cpu().numpy()
        # If demucs returns multi-channel, average
        if vocals.ndim > 1:
            vocals = vocals.mean(axis=0)
        return vocals.astype("float32")
    except Exception as e:
        logger.exception("Demucs separation failed")
        raise
