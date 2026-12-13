"""HTTP client for calling Backend Server Inference, telemetry fallback, and benchmarks."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import httpx

from edge.config import EdgeSettings

logger = logging.getLogger(__name__)


class BackendHttpClient:
    """Communicates with the FastAPI backend over HTTP."""

    def __init__(self, settings: EdgeSettings) -> None:
        self.base_url = settings.backend_url.rstrip("/")

    def send_voice_audio(
        self,
        wav_path: Path,
        device_id: str,
        language_hint: Optional[str] = None,
        execute: bool = False,
    ) -> dict[str, Any]:
        with wav_path.open("rb") as f:
            files = {"file": (wav_path.name, f, "audio/wav")}
            data: dict[str, Any] = {
                "device_id": device_id,
                "execute": str(execute).lower(),
                "source": "edge_offload",
            }
            if language_hint:
                data["language_hint"] = language_hint

            with httpx.Client(timeout=180.0) as client:
                resp = client.post(f"{self.base_url}/api/voice/command", files=files, data=data)
                resp.raise_for_status()
                return resp.json()

    def post_telemetry(self, payload: dict[str, Any]) -> bool:
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.post(f"{self.base_url}/api/telemetry", json=payload)
                return resp.is_success
        except Exception as exc:
            logger.debug("HTTP telemetry fallback failed: %s", exc)
            return False

    def post_status(self, payload: dict[str, Any]) -> bool:
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.post(f"{self.base_url}/api/devices/status", json=payload)
                return resp.is_success
        except Exception as exc:
            logger.debug("HTTP status fallback failed: %s", exc)
            return False

    def post_benchmark(self, payload: dict[str, Any]) -> bool:
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.post(f"{self.base_url}/api/benchmarks", json=payload)
                return resp.is_success
        except Exception as exc:
            logger.debug("HTTP benchmark upload failed: %s", exc)
            return False

    def post_voice_result(self, payload: dict[str, Any]) -> bool:
        try:
            with httpx.Client(timeout=5.0) as client:
                response = client.post(f"{self.base_url}/api/voice/results", json=payload)
                response.raise_for_status()
                return True
        except Exception as exc:
            logger.warning("Could not publish edge voice result: %s", exc)
            return False
