"""Edge Speech-to-Text engine using Faster-Whisper (int8) with mock support."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol

from edge.config import EdgeSettings

logger = logging.getLogger(__name__)


@dataclass
class EdgeSTTResult:
    text: str
    language: str
    language_probability: float
    engine: str = "whisper"
    token_confidence: float = 0.0


class STTEngine(Protocol):
    def transcribe(self, wav_path: Path, language_hint: Optional[str] = None) -> EdgeSTTResult: ...


class EdgeSpeechToText:
    """Runs Faster-Whisper locally on Raspberry Pi or returns mock transcripts in test mode."""

    def __init__(self, settings: EdgeSettings) -> None:
        self.settings = settings
        self._model = None
        self._model_lock = threading.Lock()

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        with self._model_lock:
            if self._model is not None:
                return self._model
            from faster_whisper import WhisperModel

            logger.info(
                "Loading Edge Faster-Whisper model=%s compute=%s",
                self.settings.whisper_model_size,
                self.settings.whisper_compute_type,
            )
            options = {"local_files_only": True, "cpu_threads": self.settings.stt_num_threads} if self.settings.stt_backend in {"dual_zipformer", "hybrid_specialist"} else {}
            self._model = WhisperModel(
                self.settings.whisper_model_size,
                device="cpu",
                compute_type=self.settings.whisper_compute_type,
                **options,
            )
        return self._model

    def transcribe(self, wav_path: Path, language_hint: Optional[str] = None) -> EdgeSTTResult:
        if self.settings.stt_backend == "mock":
            return EdgeSTTResult(
                text="bật quạt",
                language=language_hint or "vi",
                language_probability=0.94,
            )

        model = self._ensure_model()
        segments, info = model.transcribe(
            str(wav_path),
            language=language_hint if language_hint in {"vi", "en", "ja"} else None,
            beam_size=1,
            vad_filter=True,
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        lang = getattr(info, "language", None) or language_hint or "unknown"
        prob = float(getattr(info, "language_probability", 0.0) or 0.0)
        return EdgeSTTResult(text=text, language=lang, language_probability=prob)


class MockSTTEngine:
    def transcribe(self, wav_path: Path, language_hint: Optional[str] = None) -> EdgeSTTResult:
        return EdgeSTTResult(text="bật quạt", language=language_hint or "vi", language_probability=0.94, engine="mock")


FasterWhisperEngine = EdgeSpeechToText


class CustomONNXSTTEngine:
    """English-only ONNX acoustic model, loaded lazily and shared between calls."""
    def __init__(self, settings: EdgeSettings):
        self.settings = settings
        self._session = None
        self._tokens = None
        self._lock = threading.Lock()

    def _ensure_model(self):
        if self._session is not None:
            return self._session
        with self._lock:
            if self._session is not None:
                return self._session
            import json
            import onnxruntime as ort
            from edge.ai.custom_stt.tokenizer import BILINGUAL_TOKENS, TOKENS
            with open(self.settings.custom_stt_vocab_path, encoding="utf-8") as f:
                tokens = json.load(f)
            if tokens not in (TOKENS, BILINGUAL_TOKENS):
                raise ValueError("Custom STT vocabulary does not match runtime vocabulary")
            options = ort.SessionOptions()
            options.intra_op_num_threads = max(1, self.settings.custom_stt_threads)
            session = ort.InferenceSession(self.settings.custom_stt_model_path, sess_options=options, providers=["CPUExecutionProvider"])
            self._tokens = tokens
            self._session = session
            return session

    def transcribe(self, wav_path: Path, language_hint: Optional[str] = None) -> EdgeSTTResult:
        import numpy as np
        from edge.ai.custom_stt.features import log_mel, read_wav
        from edge.ai.custom_stt.tokenizer import BILINGUAL_TOKENS, greedy
        audio = read_wav(wav_path)
        if float(np.sqrt(np.mean(audio ** 2))) < 0.001:
            return EdgeSTTResult("", "unknown", 0.0, engine="custom_onnx")
        session = self._ensure_model()
        if language_hint == 'vi' and self._tokens != BILINGUAL_TOKENS:
            raise ValueError('Vietnamese requires an en_vi model vocabulary')
        features = log_mel(audio)[None, :, :]
        logits = session.run(None, {session.get_inputs()[0].name: features})[0][0]
        text, confidence = greedy(logits, self._tokens)
        if confidence < self.settings.custom_stt_min_confidence or not text.strip():
            return EdgeSTTResult("", "unknown", 0.0, engine="custom_onnx", token_confidence=confidence)
        # Token confidence estimates transcription certainty, not language probability.
        language = language_hint if language_hint in {"en", "vi"} else "en"
        return EdgeSTTResult(text, language, 0.0, engine="custom_onnx", token_confidence=confidence)
