# Speech Transcription Microservice

A containerized microservice that:
- Accepts audio files (wav/mp3/m4a/flac/ogg)
- Separates vocals from background audio (Demucs)
- Transcribes speech (OpenAI Whisper)
- Returns structured JSON including segments, timings, and pipeline metadata

This repository implements the full assessment: API, pipeline, Docker, tests, documentation, and sample audio generation.

Repository URL: [https://github.com/muhammadzubairofficial/speech-transcription-microservice](https://github.com/muhammadzubairofficial/speech-transcription-microservice)

---

## Features & API

- `POST /v1/transcribe` (multipart/form-data)
  - `file`: audio binary
  - `config` (optional JSON string) e.g.:
    ```json
    {
      "language_hint": "en",
      "enable_separation": true,
      "diarize": false,
      "model_size": "small",
      "target_sr": 16000
    }
    ```
- Response: JSON structure with `request_id`, `duration_sec`, `sample_rate`, `pipeline`, `segments`, `text`, `language`, `timings_ms`.

- OpenAPI docs: `GET /docs` when running.

---

## Quickstart (Local)

### Prerequisites
- Python 3.10+ or Docker
- ~4GB free memory for CPU-based models (more for larger models)

### Using Docker (recommended)
```bash
# Build Docker image
docker build -t speech-microservice .

# Run the container
docker run -p 8000:8000 speech-microservice

# OR using docker-compose
docker-compose up --build
```
- Service available at: [http://localhost:8000](http://localhost:8000)
- OpenAPI docs available at: [http://localhost:8000/docs](http://localhost:8000/docs)

### Without Docker (Python virtual environment)
1. Clone the repo:
```bash
git clone https://github.com/muhammadzubairofficial/speech-transcription-microservice.git
cd speech-transcription-microservice
```

2. Create and activate a virtual environment:
```bash
python3.10 -m venv venv
# Linux/Mac
source venv/bin/activate
# Windows
venv\Scripts\activate
```

3. Install system dependencies:
```bash
# Linux (Debian/Ubuntu)
sudo apt-get update && sudo apt-get install -y ffmpeg git build-essential libsndfile1

# Windows: Install ffmpeg separately and add to PATH
```

4. Install Python dependencies:
```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

5. Run the FastAPI server:
```bash
uvicorn src.main:app --host 0.0.0.0 --port 8000
```

6. Test the API:
- `POST /v1/transcribe` for audio transcription
- `GET /docs` for OpenAPI documentation

---

## Notes
- Docker ensures all dependencies (system and Python) are correctly installed.
- CPU models are memory-intensive. For larger models, ensure at least 8GB RAM.
- Sample audio and test scripts are included in the `tests/` folder.

---

## Architecture ADR (Summary)

**Pipeline**  
`decode → normalize → separation → (VAD/chunk) → ASR → (diarization) → merge → format`.  
- Decode: FFmpeg-backed loader supports wav/mp3/m4a/flac/ogg and produces waveform tensors plus metadata.  
- Normalize: loudness + target sample rate (`target_sr` default 16 kHz) to stabilize downstream models.  
- Separation: optional Demucs pass when `enable_separation=true` to isolate vocals.  
- VAD/Chunking: energy-based voice-activity detection guards ASR latency for long clips and enables batching.  
- ASR: OpenAI Whisper family; default `small` but `tiny/base/large` are available via `model_size`.  
- Diarization: optional speaker labeling when `diarize=true`, leveraging lightweight clustering on embeddings.  
- Merge: combines segments (with diarization labels when present), re-aligns timestamps, and stitches separated streams if used.  
- Format: final response JSON with `segments`, `text`, `language`, `timings_ms`, and pipeline metadata.

**Model Selection**  
- Configurable Whisper checkpoints trade accuracy vs. latency; `tiny/base` suit real-time CPU, `small` balances accuracy, `medium/large` for highest fidelity on GPU.  
- Demucs separation defaults to the light variant; heavier configs load only when explicitly requested.  
- Model cache keeps one instance per process to avoid repeated cold starts.

**Hardware Detection & Precision**  
- On startup, the service probes for CUDA; GPU loads Whisper/Demucs in half precision (`float16`) when supported, otherwise CPU uses full precision.  
- Quantized CPU weights (int8/int4) can be toggled via environment to fit low-memory deployments.

**Memory & Concurrency**  
- Designed for `uvicorn` with multiple workers (or `gunicorn -k uvicorn.workers.UvicornWorker`) using per-worker model singletons.  
- Chunked processing limits peak RAM, while Demucs/Whisper weights are shared across requests inside each worker.

**Observability**  
- Structured JSON logs include `request_id`, pipeline stage timings, and hardware/model metadata.  
- Prometheus-style timing metrics emitted per stage enable latency dashboards and alerting.

**Failure Modes & Fallbacks**  
- If Demucs or diarization fails, the pipeline continues with ASR-only results and stamps fallback reasons in metadata.  
- ASR errors return 4xx/5xx responses with request ids for traceability; transient GPU issues trigger CPU retry before surfacing an error.  
- Validation guards reject unsupported formats or oversized inputs early to protect worker stability.

