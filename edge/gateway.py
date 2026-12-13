"""Smart Room Edge Gateway orchestrating sensors, actuators, automation, MQTT, and Voice AI."""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from edge.ai.engine import InferenceRouter, VoiceInferenceOutcome
from edge.automation.rules import AutomationEngine, RuleConfig
from edge.comms.http_client import BackendHttpClient
from edge.comms.mqtt_client import EdgeMQTTClient
from edge.config import EdgeSettings
from edge.hardware.actuators import BaseActuatorController, build_actuator_controller
from edge.hardware.audio_capture import AudioRecorder
from edge.hardware.sensors import BaseSensorReader, SensorReading, build_sensor_reader

logger = logging.getLogger(__name__)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SmartRoomGateway:
    """Main controller running on the Raspberry Pi 4B."""

    def __init__(
        self,
        settings: EdgeSettings,
        sensors: Optional[BaseSensorReader] = None,
        actuators: Optional[BaseActuatorController] = None,
    ) -> None:
        self.settings = settings
        self.sensors = sensors or build_sensor_reader(settings)
        self.actuators = actuators or build_actuator_controller(settings)
        self.recorder = AudioRecorder(sample_rate=settings.audio_sample_rate)

        self.automation = AutomationEngine(
            RuleConfig(
                enabled=settings.auto_mode_default,
                temp_high_c=settings.temp_high_c,
                temp_low_c=settings.temp_low_c,
                light_low_lux=settings.light_low_lux,
                light_high_lux=settings.light_high_lux,
            )
        )
        self.http_client = BackendHttpClient(settings)
        self.ai_router = InferenceRouter(settings, self.http_client)
        self.mqtt = EdgeMQTTClient(
            settings,
            on_command=self.handle_mqtt_command,
            on_rules=self.handle_mqtt_rules,
        )

        self.inference_mode: str = settings.inference_mode
        self.latest_reading: Optional[SensorReading] = None
        self.latest_voice: Optional[VoiceInferenceOutcome] = None

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._loop_thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._stop_event.clear()
        self.mqtt.start()
        self.publish_status(source="startup")
        self._loop_thread = threading.Thread(target=self._telemetry_loop, daemon=True)
        self._loop_thread.start()
        logger.info("SmartRoomGateway started (device_id=%s, hardware=%s)", self.settings.device_id, self.settings.hardware_mode)

    def stop(self) -> None:
        self._stop_event.set()
        if self._loop_thread is not None:
            self._loop_thread.join(timeout=3.0)
        self.mqtt.stop()
        self.actuators.cleanup()
        logger.info("SmartRoomGateway stopped.")

    def _telemetry_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.tick_once()
            except Exception as exc:
                logger.exception("Error in telemetry loop: %s", exc)
            self._stop_event.wait(self.settings.telemetry_interval_sec)

    def tick_once(self) -> Optional[SensorReading]:
        """Perform one sensor read, evaluate automation rules, and publish telemetry."""
        reading = self.sensors.read()
        if reading is None or not reading.is_valid():
            logger.debug("Skipped invalid/empty sensor reading.")
            return None

        with self._lock:
            self.latest_reading = reading
            telemetry_payload = {
                "device_id": self.settings.device_id,
                "temperature": reading.temperature,
                "humidity": reading.humidity,
                "light_lux": reading.light_lux,
                "timestamp": utc_now_iso(),
            }
            if not self.mqtt.publish_telemetry(telemetry_payload):
                self.http_client.post_telemetry(telemetry_payload)

            state = self.actuators.get_state()
            decision = self.automation.evaluate(reading, state)
            if decision.has_changes:
                if decision.fan is not None:
                    self.actuators.set_fan(decision.fan)
                if decision.led is not None:
                    self.actuators.set_led(decision.led)
                self.publish_status(source="automation")

        return reading

    def current_status_payload(self, source: str = "system") -> dict[str, Any]:
        state = self.actuators.get_state()
        return {
            "device_id": self.settings.device_id,
            "fan": state.fan,
            "led": state.led,
            "auto_mode": self.automation.rules.enabled,
            "inference_mode": self.inference_mode,
            "online": True,
            "source": source,
            "timestamp": utc_now_iso(),
        }

    def publish_status(self, source: str = "system") -> dict[str, Any]:
        payload = self.current_status_payload(source=source)
        if not self.mqtt.publish_status(payload):
            self.http_client.post_status(payload)
        return payload

    def set_device(self, target: str, value: bool, source: str = "manual") -> dict[str, Any]:
        with self._lock:
            self.actuators.set_device(target, value)
            return self.publish_status(source=source)

    def set_auto_mode(self, enabled: bool, source: str = "manual") -> dict[str, Any]:
        with self._lock:
            self.automation.rules.enabled = bool(enabled)
            return self.publish_status(source=source)

    def set_inference_mode(self, mode: str) -> str:
        if mode not in {"edge", "server"}:
            raise ValueError("inference_mode must be 'edge' or 'server'")
        with self._lock:
            self.inference_mode = mode
            self.publish_status(source="mode_switch")
            return self.inference_mode

    # --- MQTT Handlers ---
    def handle_mqtt_command(self, payload: dict[str, Any]) -> None:
        command_id = payload.get("command_id", "")
        action = payload.get("action")
        target = payload.get("target")
        value = payload.get("value")
        source = payload.get("source", "mqtt")

        status = "applied"
        reason = ""
        try:
            if action == "set_device":
                if target not in {"fan", "led", "all"} or value is None:
                    raise ValueError("Invalid set_device target or value")
                self.set_device(target, bool(value), source=source)
            elif action == "set_auto_mode":
                if value is None:
                    raise ValueError("Missing value for set_auto_mode")
                self.set_auto_mode(bool(value), source=source)
            elif action == "query_status":
                self.publish_status(source=source)
            else:
                raise ValueError(f"Unsupported command action: {action}")
        except Exception as exc:
            status = "rejected"
            reason = str(exc)

        if command_id:
            self.mqtt.publish_ack(
                {
                    "command_id": command_id,
                    "device_id": self.settings.device_id,
                    "status": status,
                    "reason": reason,
                    "device_state": self.current_status_payload(source=source),
                    "timestamp": utc_now_iso(),
                }
            )

    def handle_mqtt_rules(self, payload: dict[str, Any]) -> None:
        try:
            rules = RuleConfig(
                enabled=bool(payload.get("enabled", True)),
                temp_high_c=float(payload["temp_high_c"]),
                temp_low_c=float(payload["temp_low_c"]),
                light_low_lux=float(payload["light_low_lux"]),
                light_high_lux=float(payload["light_high_lux"]),
            )
            with self._lock:
                self.automation.update_rules(rules)
                self.publish_status(source="rules_update")
            logger.info("Updated automation rules from MQTT: %s", rules)
        except Exception as exc:
            logger.warning("Rejected invalid MQTT rules payload: %s", exc)

    # --- Voice Processing ---
    def record_and_process(
        self,
        duration_sec: Optional[float] = None,
        mode: Optional[str] = None,
        language_hint: Optional[str] = None,
        execute: bool = True,
    ) -> dict[str, Any]:
        rec_dir = Path(self.settings.recordings_dir)
        rec_dir.mkdir(parents=True, exist_ok=True)
        wav_path = rec_dir / f"cmd_{int(time.time())}.wav"
        self.recorder.record_to_wav(
            wav_path,
            duration_sec=duration_sec or self.settings.audio_record_seconds,
        )
        return self.process_voice_file(wav_path, mode=mode, language_hint=language_hint, execute=execute)

    def process_voice_file(
        self,
        wav_path: Path,
        mode: Optional[str] = None,
        language_hint: Optional[str] = None,
        execute: bool = True,
    ) -> dict[str, Any]:
        outcome = self.ai_router.run_audio(
            wav_path=wav_path,
            mode=mode or self.inference_mode,
            language_hint=language_hint,
        )
        actual_execution = execute and outcome.valid and outcome.execution_allowed
        reply = self._execute_voice_outcome(outcome) if execute and outcome.execution_allowed else ""
        outcome.response_text = reply
        with self._lock:
            self.latest_voice = outcome

        # Server inference is already published by /voice/command. Publish only
        # locally inferred results here to avoid duplicate history entries.
        if outcome.mode == "edge":
            self.http_client.post_voice_result({
                "device_id": self.settings.device_id,
                "transcript": outcome.transcript,
                "detected_language": outcome.language,
                "language_source": outcome.language_source,
                "language_confidence": outcome.language_confidence,
                "parsed_intent": {
                    "intent": outcome.intent,
                    "language": outcome.language,
                    "target": outcome.target,
                    "action_value": outcome.action_value,
                    "confidence": outcome.confidence,
                    "valid": outcome.valid,
                },
                "executed": actual_execution,
                "response_text": reply,
                "inference_latency_ms": outcome.inference_latency_ms,
                "cpu_percent": outcome.cpu_percent,
                "memory_mb": outcome.memory_mb,
                "timestamp": utc_now_iso(),
            })

        self.http_client.post_benchmark(
            {
                "device_id": self.settings.device_id,
                "inference_mode": outcome.mode,
                "language": outcome.language,
                "transcript": outcome.transcript,
                "intent": outcome.intent,
                "success": outcome.valid,
                "inference_latency_ms": outcome.inference_latency_ms,
                "e2e_latency_ms": outcome.e2e_latency_ms,
                "cpu_percent": outcome.cpu_percent,
                "memory_mb": outcome.memory_mb,
                "network_bytes": outcome.network_bytes,
                "notes": f"lang_source={outcome.language_source}",
            }
        )

        return {
            "mode": outcome.mode,
            "transcript": outcome.transcript,
            "language": outcome.language,
            "language_source": outcome.language_source,
            "intent": outcome.intent,
            "valid": outcome.valid,
            "executed": actual_execution,
            "confidence": outcome.confidence,
            "reply": reply,
            "inference_latency_ms": outcome.inference_latency_ms,
            "e2e_latency_ms": outcome.e2e_latency_ms,
            "cpu_percent": outcome.cpu_percent,
            "memory_mb": outcome.memory_mb,
            "network_bytes": outcome.network_bytes,
            "device_state": self.current_status_payload(source=f"voice_{outcome.mode}"),
        }

    def _execute_voice_outcome(self, outcome: VoiceInferenceOutcome) -> str:
        if not outcome.valid or not outcome.execution_allowed:
            return _localize(
                outcome.language,
                "Không nhận diện được lệnh hợp lệ.",
                "Command not recognized.",
                "有効なコマンドを認識できませんでした。",
            )

        if outcome.intent in {"turn_on_fan", "turn_off_fan", "turn_on_led", "turn_off_led"}:
            assert outcome.target is not None and outcome.action_value is not None
            self.set_device(outcome.target, outcome.action_value, source=f"voice_{outcome.mode}")
            if outcome.intent == "turn_on_fan":
                return _localize(outcome.language, "Đã bật quạt.", "Fan turned ON.", "扇風機をつけました。")
            if outcome.intent == "turn_off_fan":
                return _localize(outcome.language, "Đã tắt quạt.", "Fan turned OFF.", "扇風機を消しました。")
            if outcome.intent == "turn_on_led":
                return _localize(outcome.language, "Đã bật đèn.", "Light turned ON.", "電気をつけました。")
            return _localize(outcome.language, "Đã tắt đèn.", "Light turned OFF.", "電気を消しました。")

        return self._format_local_query_reply(outcome.intent, outcome.language)

    def _format_local_query_reply(self, intent: str, lang: str) -> str:
        state = self.actuators.get_state()
        reading = self.latest_reading or self.sensors.read()

        if intent == "query_device_status":
            fan_lbl = ("BẬT" if state.fan else "TẮT") if lang == "vi" else ("オン" if state.fan else "オフ") if lang == "ja" else ("ON" if state.fan else "OFF")
            led_lbl = ("BẬT" if state.led else "TẮT") if lang == "vi" else ("オン" if state.led else "オフ") if lang == "ja" else ("ON" if state.led else "OFF")
            return _localize(
                lang,
                f"Quạt đang {fan_lbl}, đèn đang {led_lbl}.",
                f"Fan is {fan_lbl}, light is {led_lbl}.",
                f"扇風機は{fan_lbl}、電気は{led_lbl}です。",
            )

        if reading is None:
            return _localize(lang, "Chưa đọc được cảm biến.", "Sensor data unavailable.", "センサーデータを取得できません。")

        if intent == "query_temperature":
            return _localize(lang, f"Nhiệt độ hiện tại {reading.temperature:.1f}°C.", f"Temperature is {reading.temperature:.1f}°C.", f"現在の温度は{reading.temperature:.1f}°Cです。")
        if intent == "query_humidity":
            return _localize(lang, f"Độ ẩm hiện tại {reading.humidity:.1f}%.", f"Humidity is {reading.humidity:.1f}%.", f"現在の湿度は{reading.humidity:.1f}%です。")
        if intent == "query_light":
            if reading.light_lux is None:
                return _localize(lang, "Chưa có cảm biến ánh sáng.", "No light sensor connected.", "照度センサーがありません。")
            return _localize(lang, f"Ánh sáng hiện tại {reading.light_lux:.0f} lux.", f"Light level is {reading.light_lux:.0f} lux.", f"明るさは{reading.light_lux:.0f}ルクスです。")

        lux_part = f", ánh sáng {reading.light_lux:.0f} lux" if reading.light_lux is not None else ""
        return _localize(
            lang,
            f"Nhiệt độ {reading.temperature:.1f}°C, độ ẩm {reading.humidity:.1f}%{lux_part}.",
            f"Temperature {reading.temperature:.1f}°C, humidity {reading.humidity:.1f}%.",
            f"温度{reading.temperature:.1f}°C、湿度{reading.humidity:.1f}%です。",
        )


def _localize(lang: str, vi: str, en: str, ja: str) -> str:
    return {"vi": vi, "en": en, "ja": ja}.get(lang, en)
