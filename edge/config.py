"""Edge Gateway settings loaded from environment variables."""

from functools import lru_cache
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class EdgeSettings(BaseSettings):
    """Configuration for Raspberry Pi Edge IoT Gateway."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    device_id: str = "room-01"

    # Hardware configuration
    hardware_mode: Literal["mock", "real"] = "mock"
    sensor_type: Literal["dht22", "bme280", "mock"] = "dht22"
    light_sensor_enabled: bool = True
    dht_pin: int = 4
    fan_pin: int = 17
    led_pin: int = 27
    active_low_relay: bool = False

    telemetry_interval_sec: float = 5.0

    # Automation defaults
    auto_mode_default: bool = True
    temp_high_c: float = 30.0
    temp_low_c: float = 27.0
    light_low_lux: float = 150.0
    light_high_lux: float = 250.0

    # Voice AI settings
    inference_mode: Literal["edge", "server"] = "edge"
    stt_backend: Literal["faster_whisper", "mock", "custom_onnx", "hybrid_onnx", "dual_zipformer", "hybrid_specialist"] = "faster_whisper"
    stt_vi_model_path: str = "./models/sherpa-vi"
    stt_en_model_path: str = "./models/sherpa-en"
    stt_num_threads: int = Field(default=2, ge=1, le=16)
    stt_max_concurrent: int = Field(default=1, ge=1, le=8)
    stt_preload_models: bool = False
    lid_confidence_threshold: float = Field(default=0.75, ge=0, le=1)
    stt_fallback_backend: Literal["faster_whisper", "reject"] = "faster_whisper"
    stt_enable_cloud_fallback: bool = False
    custom_stt_model_path: str = "./artifacts/stt/custom_stt_fp32.onnx"
    custom_stt_vocab_path: str = "./artifacts/stt/vocab.json"
    custom_stt_threads: int = 4
    custom_stt_min_confidence: float = 0.4
    custom_stt_languages: str = "en"
    whisper_model_size: str = "tiny"
    whisper_compute_type: str = "int8"
    cnn_model_path: str = "./models/language_cnn_model.pt"
    confidence_threshold: float = 0.55

    # Audio capture
    audio_sample_rate: int = 16000
    audio_record_seconds: float = 4.0
    recordings_dir: str = "./recordings"

    # Backend & MQTT
    backend_url: str = "http://localhost:8000"
    mqtt_enabled: bool = True
    mqtt_broker_host: str = "localhost"
    mqtt_broker_port: int = 1883
    mqtt_username: str = ""
    mqtt_password: str = ""
    mqtt_topic_prefix: str = "smartroom"
    mqtt_tls: bool = False

    # Optional local Pi control web UI
    web_ui_enabled: bool = True
    web_ui_host: str = "0.0.0.0"
    web_ui_port: int = 5000


@lru_cache
def get_edge_settings() -> EdgeSettings:
    return EdgeSettings()
