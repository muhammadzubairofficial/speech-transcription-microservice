# src/models/whisper_loader.py
import whisper
from loguru import logger

_whisper_models = {}

def get_whisper_model(name: str = "small"):
    if name in _whisper_models:
        return _whisper_models[name]
    try:
        model = whisper.load_model(name)
        _whisper_models[name] = model
        logger.info(f"Loaded Whisper model '{name}'")
        return model
    except Exception as e:
        logger.exception("Failed to load Whisper model")
        raise
