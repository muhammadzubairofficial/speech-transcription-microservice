# src/main.py
from fastapi import FastAPI
from src.api.router import router
from loguru import logger
import os

def create_app():
    app = FastAPI(
        title="Speech Transcription Microservice",
        description="Separates vocals with Demucs and transcribes using Whisper.",
        version="0.1.0",
    )
    app.include_router(router)
    return app

app = create_app()

@app.on_event("startup")
async def startup_event():
    logger.info("Starting up transcription service...")
    # Note: models are lazily loaded on first request (keeps cold-start faster)
    # We could eagerly load here if desired.
