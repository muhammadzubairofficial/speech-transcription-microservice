# src/cli.py
"""
Simple CLI to post an audio file to the /v1/transcribe endpoint.
Usage:
  python -m src.cli path/to/audio.wav [--url http://localhost:8000]
"""
import sys
import requests
import json
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", help="Path to audio file")
    parser.add_argument("--url", default="http://localhost:8000/v1/transcribe", help="Endpoint URL")
    parser.add_argument("--language", default=None, help="Language hint")
    parser.add_argument("--model", default="small", help="Whisper model size")
    args = parser.parse_args()

    cfg = {
        "language_hint": args.language,
        "enable_separation": True,
        "diarize": False,
        "model_size": args.model
    }

    with open(args.file, "rb") as fh:
        files = {
            "file": (args.file, fh, "application/octet-stream"),
            "config": (None, json.dumps(cfg), "application/json")
        }
        resp = requests.post(args.url, files=files, timeout=120)
        print("Status:", resp.status_code)
        try:
            print(json.dumps(resp.json(), indent=2))
        except Exception:
            print(resp.text)

if __name__ == "__main__":
    main()
