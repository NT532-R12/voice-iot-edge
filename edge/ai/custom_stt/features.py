"""Deterministic 16 kHz log-mel features shared by training and ONNX runtime."""
import wave
from functools import lru_cache
from pathlib import Path
import numpy as np

SAMPLE_RATE = 16000
N_FFT = 400
HOP = 160
N_MELS = 80

def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), 'rb') as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getcomptype()) != (1, 2, SAMPLE_RATE, 'NONE'):
            raise ValueError('Expected PCM16 mono 16 kHz WAV')
        audio = np.frombuffer(f.readframes(f.getnframes()), dtype='<i2').astype(np.float32) / 32768.0
    if not audio.size:
        raise ValueError('Empty WAV')
    return audio

@lru_cache(maxsize=1)
def mel_filterbank():
    hz = np.linspace(0, SAMPLE_RATE / 2, N_FFT // 2 + 1)
    mel_max = 2595 * np.log10(1 + (SAMPLE_RATE / 2) / 700)
    hz_points = 700 * (10 ** (np.linspace(0, mel_max, N_MELS + 2) / 2595) - 1)
    left = (hz[:, None] - hz_points[:-2]) / np.maximum(hz_points[1:-1] - hz_points[:-2], 1e-8)
    right = (hz_points[2:] - hz[:, None]) / np.maximum(hz_points[2:] - hz_points[1:-1], 1e-8)
    return np.maximum(0, np.minimum(left, right)).astype(np.float32)

def log_mel(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise ValueError('Audio must be a finite nonempty mono waveform')
    if len(audio) < N_FFT:
        audio = np.pad(audio, (0, N_FFT - len(audio)))
    frames = np.lib.stride_tricks.sliding_window_view(audio, N_FFT)[::HOP]
    window = np.hanning(N_FFT + 1)[:-1].astype(np.float32)
    power = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
    return np.log(np.maximum(power @ mel_filterbank(), 1e-10)).astype(np.float32)
