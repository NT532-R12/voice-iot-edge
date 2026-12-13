"""Inference router supporting Edge (on-device) and Server (offloaded) voice processing."""

from __future__ import annotations

import time
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import psutil

from edge.ai.intent_parser import EdgeParsedIntent, parse_intent_edge
from edge.ai.audio_utils import validate_edge_wav
from edge.ai.language_id import EdgeLanguageIdentifier
from edge.ai.stt_edge import CustomONNXSTTEngine, EdgeSpeechToText
from edge.ai.sherpa_stt import EnglishZipformerSTT, VietnameseZipformerSTT
from edge.comms.http_client import BackendHttpClient

logger = logging.getLogger(__name__)
from edge.config import EdgeSettings


@dataclass
class VoiceInferenceOutcome:
    mode: str
    transcript: str
    language: str
    language_source: str
    intent: str
    target: Optional[str]
    action_value: Optional[bool]
    valid: bool
    confidence: float
    inference_latency_ms: float
    e2e_latency_ms: float
    cpu_percent: float
    memory_mb: float
    network_bytes: int
    response_text: str = ""
    language_confidence: float = 0.0
    cnn_latency_ms: float = 0.0
    stt_latency_ms: float = 0.0
    parser_valid: bool = False
    would_execute: bool = False
    execution_allowed: bool = True
    lid_language: str = "unknown"
    lid_confidence: float = 0.0


class InferenceRouter:
    """Switches seamlessly between Edge and Server voice inference for comparison."""

    def __init__(self, settings: EdgeSettings, http_client: BackendHttpClient) -> None:
        self.settings = settings
        self.http_client = http_client
        self.lang_id = EdgeLanguageIdentifier(settings.cnn_model_path)
        self.stt = EdgeSpeechToText(settings)
        self.custom_stt = CustomONNXSTTEngine(settings) if settings.stt_backend in {"custom_onnx", "hybrid_onnx"} else None
        self._dual_lock = threading.BoundedSemaphore(settings.stt_max_concurrent)
        self.sherpa_en = EnglishZipformerSTT(settings.stt_en_model_path, settings.stt_num_threads)
        self.sherpa_vi = VietnameseZipformerSTT(settings.stt_vi_model_path, settings.stt_num_threads)
        if settings.stt_backend in {'dual_zipformer', 'hybrid_specialist'} and settings.stt_preload_models:
            engines = (self.sherpa_vi,) if settings.stt_backend == 'hybrid_specialist' else (self.sherpa_en, self.sherpa_vi)
            for engine in engines:
                try:
                    engine._ensure_model()
                except Exception:
                    logger.exception('Specialist model preload failed; configured fallback remains available')
        self._proc = psutil.Process()

    def run_audio(
        self,
        wav_path: Path,
        mode: Optional[str] = None,
        language_hint: Optional[str] = None,
    ) -> VoiceInferenceOutcome:
        active_mode = mode or self.settings.inference_mode
        if active_mode == "server":
            return self._run_server(wav_path, language_hint=language_hint)
        if self.settings.stt_backend in {'dual_zipformer', 'hybrid_specialist'}:
            with self._dual_lock:
                return self._run_dual(wav_path, language_hint)
        return self._run_edge(wav_path, language_hint=language_hint)

    def _run_dual(self, wav_path: Path, language_hint: Optional[str]) -> VoiceInferenceOutcome:
        """Experimental recognition-only route; no calibrated STT safety score exists yet."""
        from edge.ai.stt_edge import EdgeSTTResult
        t0 = time.perf_counter()
        validate_edge_wav(wav_path)
        hint = (language_hint or '').strip().lower()
        lid_start = time.perf_counter()
        cnn_lang, cnn_conf = self.lang_id.predict(wav_path)
        cnn_ms = (time.perf_counter() - lid_start) * 1000
        selected = hint if hint in {'en', 'vi', 'ja'} else cnn_lang
        # A hint is not proof of language; require a confident CNN agreement.
        certain = (not hint or hint in {'en', 'vi', 'ja'}) and selected in {'en', 'vi', 'ja'} and cnn_conf >= self.settings.lid_confidence_threshold and (not hint or hint == cnn_lang)
        result = EdgeSTTResult('', 'unknown', 0.0, engine='rejected')
        source = 'rejected'
        stt_start = time.perf_counter()
        if certain:
            try:
                if selected == 'en' and self.settings.stt_backend == 'dual_zipformer':
                    result = self.sherpa_en.transcribe(wav_path, selected)
                elif selected == 'vi':
                    result = self.sherpa_vi.transcribe(wav_path, selected)
                else:
                    result = self.stt.transcribe(wav_path, selected)
                if not result.text:
                    raise ValueError('Empty STT result')
                source = result.engine
            except Exception:
                logger.warning('Specialist unavailable or empty; applying configured fallback', exc_info=True)
                if self.settings.stt_fallback_backend == 'faster_whisper':
                    try:
                        result = self.stt.transcribe(wav_path, selected)
                        source = 'whisper_fallback'
                    except Exception:
                        logger.warning('Local fallback failed', exc_info=True)
                if not result.text and self.settings.stt_enable_cloud_fallback:
                    try:
                        cloud = self._run_server(wav_path, selected)
                        # Until safety is calibrated, dual mode cannot actuate.
                        cloud.parser_valid = cloud.valid
                        cloud.would_execute = cloud.valid
                        cloud.execution_allowed = False
                        cloud.mode = 'edge'
                        cloud.language_source = 'server_fallback'
                        return cloud
                    except Exception:
                        logger.warning('Cloud fallback failed', exc_info=True)
        # A rejected LID is never forced into a specialist, even if hint is present.
        lang = selected if certain and result.text else 'unknown'
        parsed = parse_intent_edge(result.text, language_hint=lang)
        elapsed = round((time.perf_counter() - t0) * 1000, 2)
        return VoiceInferenceOutcome(mode='edge', transcript=result.text, language=lang,
            language_source=source, intent=parsed.intent, target=parsed.target,
            action_value=parsed.action_value, valid=parsed.valid, confidence=parsed.confidence,
            inference_latency_ms=elapsed, e2e_latency_ms=elapsed,
            cpu_percent=psutil.cpu_percent(interval=None),
            memory_mb=round(self._proc.memory_info().rss / 1048576, 2), network_bytes=0,
            language_confidence=cnn_conf if certain else 0.0, cnn_latency_ms=cnn_ms,
            stt_latency_ms=(time.perf_counter() - stt_start) * 1000 if certain else 0.0,
            parser_valid=parsed.valid, would_execute=parsed.valid, execution_allowed=False,
            lid_language=cnn_lang or 'unknown', lid_confidence=cnn_conf)

    def _run_edge(self, wav_path: Path, language_hint: Optional[str]) -> VoiceInferenceOutcome:
        t0 = time.perf_counter()
        psutil.cpu_percent(interval=None)

        validate_edge_wav(wav_path)

        cnn_lang, cnn_conf = self.lang_id.predict(wav_path)
        # Keep Whisper independent unless an explicit language_hint was provided,
        # so Whisper can override CNN when they disagree.
        custom_languages = {x.strip() for x in self.settings.custom_stt_languages.split(',')} & {'en', 'vi'}
        selected_lang = language_hint or (cnn_lang if cnn_conf >= self.settings.confidence_threshold else None)
        custom_requested = self.settings.stt_backend == "custom_onnx"
        hybrid_selected = self.settings.stt_backend == "hybrid_onnx" and selected_lang in custom_languages
        if custom_requested or hybrid_selected:
            try:
                stt_res = self.custom_stt.transcribe(wav_path, language_hint=selected_lang)
                if hybrid_selected and not stt_res.text:
                    stt_res = self.stt.transcribe(wav_path, language_hint=language_hint)
            except Exception:
                if not hybrid_selected:
                    raise
                logger.exception('Custom STT failed; falling back to Faster-Whisper')
                stt_res = self.stt.transcribe(wav_path, language_hint=language_hint)
        else:
            stt_res = self.stt.transcribe(wav_path, language_hint=language_hint)

        if stt_res.engine == "custom_onnx":
            lang = stt_res.language if stt_res.text else "unknown"
            lang_source = "custom_onnx"
            lang_conf = cnn_conf if cnn_lang == lang and stt_res.text else 0.0
        elif cnn_lang and cnn_lang == stt_res.language:
            lang = cnn_lang
            lang_source = "cnn+whisper"
            lang_conf = max(cnn_conf, stt_res.language_probability)
        elif stt_res.language != "unknown":
            lang = stt_res.language
            lang_source = "whisper"
            lang_conf = stt_res.language_probability
        elif cnn_lang:
            lang = cnn_lang
            lang_source = "cnn"
            lang_conf = cnn_conf
        else:
            lang = "unknown"
            lang_source = "none"
            lang_conf = 0.0

        parsed: EdgeParsedIntent = parse_intent_edge(stt_res.text, language_hint=lang)
        conf = round((parsed.confidence + lang_conf) / 2.0, 3) if parsed.valid and lang_conf > 0 else parsed.confidence
        inf_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        cpu = psutil.cpu_percent(interval=None)
        mem_mb = round(self._proc.memory_info().rss / (1024 * 1024), 2)

        return VoiceInferenceOutcome(
            mode="edge",
            transcript=stt_res.text,
            language=parsed.language,
            language_source=lang_source,
            intent=parsed.intent,
            target=parsed.target,
            action_value=parsed.action_value,
            valid=parsed.valid,
            confidence=conf,
            inference_latency_ms=inf_ms,
            e2e_latency_ms=inf_ms,
            cpu_percent=cpu,
            memory_mb=mem_mb,
            network_bytes=0,
            language_confidence=lang_conf,
        )

    def _run_server(self, wav_path: Path, language_hint: Optional[str]) -> VoiceInferenceOutcome:
        t0 = time.perf_counter()
        psutil.cpu_percent(interval=None)
        audio_size = wav_path.stat().st_size

        effective_hint = language_hint
        if not effective_hint:
            cnn_lang, _ = self.lang_id.predict(wav_path)
            if cnn_lang in {"vi", "en", "ja"}:
                effective_hint = cnn_lang

        res = self.http_client.send_voice_audio(
            wav_path=wav_path,
            device_id=self.settings.device_id,
            language_hint=effective_hint,
            execute=False,  # Gateway executes locally & sends ACK/status uniformly
        )
        e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        cpu = psutil.cpu_percent(interval=None)
        mem_mb = round(self._proc.memory_info().rss / (1024 * 1024), 2)

        parsed = res.get("parsed_intent", {})
        return VoiceInferenceOutcome(
            mode="server",
            transcript=res.get("transcript", ""),
            language=res.get("detected_language", "unknown"),
            language_source=res.get("language_source", "server"),
            intent=parsed.get("intent", "unknown"),
            target=parsed.get("target"),
            action_value=parsed.get("action_value"),
            valid=bool(parsed.get("valid", False)),
            confidence=float(parsed.get("confidence", 0.0)),
            inference_latency_ms=float(res.get("inference_latency_ms", e2e_ms)),
            e2e_latency_ms=e2e_ms,
            cpu_percent=cpu,
            memory_mb=mem_mb,
            network_bytes=audio_size,
            response_text=res.get("response_text", ""),
            language_confidence=float(res.get("language_confidence", 0.0)),
        )
