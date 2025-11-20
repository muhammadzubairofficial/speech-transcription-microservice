# ----------------------------------------------------------
# Base Python Image
# ----------------------------------------------------------
    FROM python:3.10-slim

    # ----------------------------------------------------------
    # Install system packages
    # ----------------------------------------------------------
    RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        git \
        gcc \
        g++ \
        make \
        build-essential \
        && rm -rf /var/lib/apt/lists/*
    
    
    # ----------------------------------------------------------
    # Working directory
    # ----------------------------------------------------------
    WORKDIR /app
    
    # ----------------------------------------------------------
    # Install PyTorch (CPU) + Torchaudio
    # ----------------------------------------------------------
    RUN pip install --upgrade pip setuptools wheel
    
    # PyTorch (CPU build) + Torchaudio
    RUN pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
    
    # ----------------------------------------------------------
    # Copy requirements and install
    # ----------------------------------------------------------
    COPY requirements.txt /app/requirements.txt
    RUN pip install --no-cache-dir -r /app/requirements.txt
    
    # ----------------------------------------------------------
    # Copy application code
    # ----------------------------------------------------------
    COPY . /app
    
    # ----------------------------------------------------------
    # Environment settings
    # ----------------------------------------------------------
    ENV PYTHONUNBUFFERED=1
    ENV PYTHONDONTWRITEBYTECODE=1
    
    # ----------------------------------------------------------
    # Expose FastAPI port
    # ----------------------------------------------------------
    EXPOSE 8000
    
    # ----------------------------------------------------------
    # Start the server
    # ----------------------------------------------------------
    CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
    