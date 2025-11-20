# generate_sample_audio.py
# Creates three short synthetic sample audio files under sample_audio/
import os
import numpy as np
import soundfile as sf
from scipy.signal import chirp

os.makedirs("sample_audio", exist_ok=True)
sr = 16000
duration = 12.0

def write_wav(filename, data):
    sf.write(filename, data.astype(np.float32), sr)
    print("Wrote", filename)

# 1) clean speech-like chirp (simulates a voice)
t = np.linspace(0, duration, int(sr*duration), endpoint=False)
speech_like = 0.2 * chirp(t, f0=220, f1=440, t1=duration, method='linear')
# Add amplitude envelope to mimic syllables
envelope = (np.sin(2 * np.pi * 1.5 * t) + 1.1) / 2.5
clean = speech_like * envelope
write_wav("sample_audio/sample_clean.wav", clean)

# 2) cafe noise (speech + broadband noise)
noise = 0.08 * np.random.randn(len(t))
speech = clean * 0.9
cafe = speech + noise + 0.03*np.sin(2*np.pi*60*t)  # low hum
write_wav("sample_audio/sample_cafe.wav", cafe)

# 3) music background (speech + music-like tone)
music = 0.12 * np.sin(2*np.pi*220*t) + 0.06*np.sin(2*np.pi*330*t)
music_bg = speech*0.8 + music
write_wav("sample_audio/sample_music_bg.wav", music_bg)

print("Sample audio generated in sample_audio/")
