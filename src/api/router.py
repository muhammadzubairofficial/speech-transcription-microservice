# src/api/router.py
import io
import time
import uuid
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from src.api.schemas import ConfigIn, TranscriptionResponse
from src.pipeline.loader import decode_audio_bytes
from src.pipeline.separator import separate_vocals_with_demucs
from src.pipeline.vad import extract_voiced_segments
from src.pipeline.asr import transcribe_audio_segments
from src.config import settings
from loguru import logger
import json

router = APIRouter()

MAX_BYTES = settings.max_file_size_mb * 1024 * 1024

@router.post("/v1/transcribe", response_model=TranscriptionResponse)
async def transcribe_endpoint(file: UploadFile = File(...), config: str = Form(None)):
    request_id = str(uuid.uuid4())
    t_start = time.time()
    timings = {}
    # Parse config JSON string if provided
    try:
        cfg = ConfigIn.parse_obj(json.loads(config)) if config else ConfigIn()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid config JSON: {e}")

    if file.content_type not in ("audio/wav", "audio/x-wav", "audio/mpeg", "audio/mp3", "audio/mp4", "audio/x-flac", "audio/ogg", "audio/flac", "audio/aac"):
        # Allow common audio mimetypes; ffmpeg can decode many.
        pass

    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail=f"File too large ({len(data)} bytes)")

    # decode
    t0 = time.time()
    try:
        audio_np, sr = decode_audio_bytes(data, target_sr=cfg.target_sr or settings.target_sr)
    except Exception as e:
        logger.exception("Decode failure")
        raise HTTPException(status_code=422, detail=f"Decode failure: {e}")
    timings['load'] = (time.time() - t0) * 1000.0

    duration_sec = float(len(audio_np) / sr)

    # separation
    t0 = time.time()
    separation_meta = {"enabled": bool(cfg.enable_separation), "method": None, "success": False}
    vocals = audio_np
    if cfg.enable_separation:
        try:
            vocals = separate_vocals_with_demucs(audio_np, sr)
            separation_meta.update({"method": "demucs", "success": True})
        except Exception as e:
            logger.warning(f"Separation failed: {e}")
            separation_meta.update({"method": "demucs", "success": False})
            # fallback: keep original audio as vocals; detector will log
            vocals = audio_np
    timings['separation'] = (time.time() - t0) * 1000.0

    # VAD -> segments (start,end,sample arrays)
    t0 = time.time()
    voiced_segments = extract_voiced_segments(vocals, sr)
    timings['vad'] = (time.time() - t0) * 1000.0

    # ASR
    t0 = time.time()
    try:
        asr_result = transcribe_audio_segments(voiced_segments, sr, model_size=(cfg.model_size or settings.whisper_model), language=cfg.language_hint)
    except Exception as e:
        logger.exception("Transcription failed")
        raise HTTPException(status_code=500, detail={"request_id": request_id, "error": str(e)})
    timings['transcription'] = (time.time() - t0) * 1000.0

    total_ms = (time.time() - t_start) * 1000.0
    timings['total'] = total_ms

    response = {
        "request_id": request_id,
        "duration_sec": duration_sec,
        "sample_rate": sr,
        "pipeline": {
            "separation": separation_meta,
            "transcription": {"model": cfg.model_size or settings.whisper_model}
        },
        "segments": asr_result["segments"],
        "text": asr_result["text"],
        "language": asr_result.get("language", cfg.language_hint),
        "timings_ms": timings
    }
    return JSONResponse(status_code=200, content=response)
