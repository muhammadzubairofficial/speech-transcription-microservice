# src/models/demucs_loader.py
import torch
from demucs.pretrained import get_model as demucs_get_model
from loguru import logger

_demucs_model = None

def get_demucs_model():
    global _demucs_model
    if _demucs_model is not None:
        return _demucs_model
    # We choose "htdemucs" for vocal separation quality
    try:
        model = demucs_get_model('htdemucs')  # downloads on first run
        # put on cpu or cuda if available
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()
        _demucs_model = model
        logger.info(f"Loaded Demucs model on {device}")
        return _demucs_model
    except Exception as e:
        logger.exception("Failed to load Demucs model")
        raise
