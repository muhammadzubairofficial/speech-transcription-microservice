# src/api/schemas.py
from pydantic import BaseModel
from typing import List, Optional, Dict, Any

class ConfigIn(BaseModel):
    language_hint: Optional[str] = None
    enable_separation: Optional[bool] = True
    diarize: Optional[bool] = False
    model_size: Optional[str] = "small"
    target_sr: Optional[int] = 16000

class Segment(BaseModel):
    start: float
    end: float
    text: str

class PipelineInfo(BaseModel):
    separation: Dict[str, Any]
    transcription: Dict[str, Any]

class TranscriptionResponse(BaseModel):
    request_id: str
    duration_sec: float
    sample_rate: int
    pipeline: PipelineInfo
    segments: List[Segment]
    text: str
    language: Optional[str]
    timings_ms: Dict[str, float]
