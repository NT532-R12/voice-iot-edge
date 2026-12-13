"""Sherpa adapters. No model download or network access during inference."""
from __future__ import annotations

import threading
import wave
from pathlib import Path

from edge.ai.audio_utils import validate_edge_wav
from edge.ai.stt_edge import EdgeSTTResult


class VietnameseZipformerSTT:
    """Offline transducer for Apache-2.0 dangvansam/viet-asr INT8."""
    filenames = {'encoder': 'encoder.int8.onnx', 'decoder': 'decoder.int8.onnx',
                 'joiner': 'joiner.int8.onnx', 'tokens': 'tokens.txt'}

    def __init__(self, model_dir: str, threads: int = 2):
        self.model_dir = Path(model_dir)
        self.threads = threads
        self._model = None
        self._lock = threading.Lock()
        self._decode_lock = threading.Lock()

    def _ensure_model(self):
        with self._lock:
            if self._model is None:
                paths = {k: self.model_dir / v for k, v in self.filenames.items()}
                missing = [str(p) for p in paths.values() if not p.is_file()]
                if missing:
                    raise FileNotFoundError('Missing Vietnamese model files: ' + ', '.join(missing))
                import sherpa_onnx
                self._model = sherpa_onnx.OfflineRecognizer.from_transducer(
                    **{k: str(v) for k, v in paths.items()}, num_threads=self.threads,
                    sample_rate=16000, feature_dim=80, decoding_method='greedy_search', provider='cpu')
            return self._model

    def transcribe(self, wav_path: Path, language_hint=None):
        import numpy as np
        validate_edge_wav(wav_path)
        with wave.open(str(wav_path), 'rb') as f:
            samples = np.frombuffer(f.readframes(f.getnframes()), dtype='<i2').astype(np.float32) / 32768.0
        if not samples.size or float(np.sqrt(np.mean(samples * samples))) < 0.001:
            return EdgeSTTResult('', 'unknown', 0.0, engine='sherpa_vi')
        model = self._ensure_model()
        with self._decode_lock:
            stream = model.create_stream()
            stream.accept_waveform(16000, samples)
            model.decode_stream(stream)
            text = stream.result.text.strip()
        return EdgeSTTResult(text, 'vi' if text else 'unknown', 0.0, engine='sherpa_vi')


class EnglishZipformerSTT:
    """Streaming transducer used with a complete PCM16 WAV; model is lazy-loaded."""
    filenames = {
        'encoder': 'encoder-epoch-99-avg-1.int8.onnx',
        'decoder': 'decoder-epoch-99-avg-1.int8.onnx',
        'joiner': 'joiner-epoch-99-avg-1.int8.onnx',
        'tokens': 'tokens.txt',
    }

    def __init__(self, model_dir: str, threads: int = 2):
        self.model_dir = Path(model_dir)
        self.threads = threads
        self._model = None
        self._lock = threading.Lock()
        self._decode_lock = threading.Lock()

    def _ensure_model(self):
        with self._lock:
            if self._model is None:
                paths = {k: self.model_dir / v for k, v in self.filenames.items()}
                missing = [str(p) for p in paths.values() if not p.is_file()]
                if missing:
                    raise FileNotFoundError('Missing Sherpa model files: ' + ', '.join(missing))
                import sherpa_onnx
                self._model = sherpa_onnx.OnlineRecognizer.from_transducer(
                    **{k: str(v) for k, v in paths.items()}, num_threads=self.threads,
                    sample_rate=16000, feature_dim=80, decoding_method='greedy_search',
                    provider='cpu')
            return self._model

    def transcribe(self, wav_path: Path, language_hint=None) -> EdgeSTTResult:
        import numpy as np
        validate_edge_wav(wav_path)
        with wave.open(str(wav_path), 'rb') as f:
            samples = np.frombuffer(f.readframes(f.getnframes()), dtype='<i2').astype(np.float32) / 32768.0
        if not samples.size or float(np.sqrt(np.mean(samples * samples))) < 0.001:
            return EdgeSTTResult('', 'unknown', 0.0, engine='sherpa_en')
        model = self._ensure_model()
        with self._decode_lock:
            stream = model.create_stream()
            stream.accept_waveform(16000, samples)
            # Sherpa's offline-file example appends 0.66 s of silence.
            stream.accept_waveform(16000, np.zeros(10560, dtype=np.float32))
            stream.input_finished()
            while model.is_ready(stream):
                model.decode_stream(stream)
            text = model.get_result(stream).strip()
        return EdgeSTTResult(text, 'en' if text else 'unknown', 0.0, engine='sherpa_en')
