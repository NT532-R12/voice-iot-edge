"""Lightweight 1D & 2D (Log-Mel Spectrogram) CNN language classifiers for Raspberry Pi Edge."""

from __future__ import annotations

import logging
import math
import struct
import wave
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

LANG_LABELS = ("en", "ja", "vi")
TARGET_SAMPLES = 64000  # 4s @ 16kHz


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _create_mel_filterbank(
    torch_mod,
    sample_rate: int = 16000,
    n_fft: int = 512,
    n_mels: int = 64,
    f_min: float = 50.0,
    f_max: float = 7600.0,
):
    n_freqs = n_fft // 2 + 1
    mel_pts = [_hz_to_mel(f_min) + i * (_hz_to_mel(f_max) - _hz_to_mel(f_min)) / (n_mels + 1) for i in range(n_mels + 2)]
    hz_pts = [_mel_to_hz(m) for m in mel_pts]
    bins = [int(math.floor((n_fft + 1) * h / sample_rate)) for h in hz_pts]

    fb = torch_mod.zeros(n_freqs, n_mels, dtype=torch_mod.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            for k in range(left, min(center, n_freqs)):
                fb[k, m - 1] = (k - left) / (center - left)
        if right > center:
            for k in range(center, min(right, n_freqs)):
                fb[k, m - 1] = (right - k) / (right - center)
    return fb


def build_lang_cnn(arch: str = "1d", num_classes: int = 3):
    """Construct either the 1D raw-waveform CNN or the 2D Log-Mel Spectrogram CNN."""
    import torch
    import torch.nn as nn

    class LightweightLangCNN(nn.Module):
        def __init__(self, classes: int = 3) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv1d(1, 16, kernel_size=9, stride=2, padding=4),
                nn.BatchNorm1d(16),
                nn.ReLU(),
                nn.MaxPool1d(4),
                nn.Conv1d(16, 32, kernel_size=7, stride=2, padding=3),
                nn.BatchNorm1d(32),
                nn.ReLU(),
                nn.MaxPool1d(4),
                nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(0.3),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, classes),
            )

        def forward(self, x):  # type: ignore[override]
            return self.classifier(self.features(x))

    class LightweightLangCNN2D(nn.Module):
        def __init__(self, classes: int = 3, n_fft: int = 512, hop_length: int = 256, n_mels: int = 64) -> None:
            super().__init__()
            self.n_fft = n_fft
            self.hop_length = hop_length
            self.register_buffer("window", torch.hann_window(n_fft))
            self.register_buffer("mel_fb", _create_mel_filterbank(torch, 16000, n_fft, n_mels))
            self.features = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=3, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(0.3),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, classes),
            )

        def _to_log_mel(self, x: torch.Tensor) -> torch.Tensor:
            wav = x.squeeze(1)
            stft = torch.stft(
                wav,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                window=self.window,
                return_complex=True,
            )
            power = stft.abs().pow(2.0).transpose(1, 2)
            mel = torch.matmul(power, self.mel_fb).transpose(1, 2)
            log_mel = torch.log(mel + 1e-6)
            mean = log_mel.mean(dim=(-2, -1), keepdim=True)
            std = log_mel.std(dim=(-2, -1), keepdim=True).clamp(min=1e-5)
            return ((log_mel - mean) / std).unsqueeze(1)

        def forward(self, x):  # type: ignore[override]
            spec = self._to_log_mel(x)
            return self.classifier(self.features(spec))

    if arch == "groupnorm":
        model = LightweightLangCNN2D(classes=num_classes)
        model.features = nn.Sequential(*[
            nn.GroupNorm(4, layer.num_features) if isinstance(layer, nn.BatchNorm2d) else layer
            for layer in model.features
        ])
        return model
    if arch == "dscnn":
        model = LightweightLangCNN2D(classes=num_classes)
        layers = [nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2)]
        for inp, out in ((16, 32), (32, 64), (64, 128)):
            layers.extend([nn.Conv2d(inp, inp, 3, padding=1, groups=inp), nn.BatchNorm2d(inp), nn.ReLU(),
                           nn.Conv2d(inp, out, 1), nn.BatchNorm2d(out), nn.ReLU(), nn.MaxPool2d(2)])
        layers.append(nn.AdaptiveAvgPool2d(1))
        model.features = nn.Sequential(*layers)
        return model
    if arch == "2d":
        return LightweightLangCNN2D(classes=num_classes)
    return LightweightLangCNN(classes=num_classes)


class EdgeLanguageIdentifier:
    """Loads an optional PyTorch 1D or 2D CNN checkpoint to classify spoken language."""

    def __init__(self, model_path: Optional[str] = None) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.arch = "1d"
        self.labels = LANG_LABELS
        self._model = None
        self._torch = None
        self._load()

    def _load(self) -> None:
        if self.model_path is None or not self.model_path.exists():
            return
        try:
            import torch

            checkpoint = torch.load(str(self.model_path), map_location="cpu")
            if isinstance(checkpoint, dict) and checkpoint.get('frontend') not in (None, 'legacy'):
                raise ValueError('Checkpoint uses an unsupported preprocessing frontend; refusing mismatched inference')
            arch = checkpoint.get("arch", "1d") if isinstance(checkpoint, dict) else "1d"
            labels = tuple(checkpoint.get('labels', LANG_LABELS)) if isinstance(checkpoint, dict) else LANG_LABELS
            if len(labels) not in (3, 4) or set(labels) not in (set(LANG_LABELS), set(LANG_LABELS) | {'unknown'}):
                raise ValueError('Invalid language classifier labels')
            model = build_lang_cnn(arch=arch, num_classes=len(labels))
            state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
            model.load_state_dict(state_dict)
            model.eval()
            self.arch = arch
            self.labels = labels
            self._model = model
            self._torch = torch
            logger.info("Loaded Edge %s CNN language model from %s", arch.upper(), self.model_path)
        except Exception as exc:
            logger.warning("Failed loading Edge CNN model (%s); relying on Whisper detection.", exc)

    def predict(self, wav_path: Path) -> tuple[Optional[str], float]:
        if self._model is None or self._torch is None:
            return None, 0.0
        with wave.open(str(wav_path), "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        count = len(raw) // 2
        values = [v / 32768.0 for v in struct.unpack(f"<{count}h", raw[: count * 2])]
        if len(values) >= TARGET_SAMPLES:
            values = values[:TARGET_SAMPLES]
        else:
            values.extend([0.0] * (TARGET_SAMPLES - len(values)))

        tensor = self._torch.tensor(values, dtype=self._torch.float32).unsqueeze(0).unsqueeze(0)
        with self._torch.no_grad():
            probs = self._torch.softmax(self._model(tensor), dim=-1)[0]
            idx = int(self._torch.argmax(probs).item())
            return self.labels[idx], float(probs[idx].item())
