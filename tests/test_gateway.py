"""End-to-end mock tests for SmartRoomGateway."""

import struct
import wave
from pathlib import Path

from fastapi.testclient import TestClient
from edge.config import EdgeSettings
from edge.gateway import SmartRoomGateway
from edge.hardware.sensors import MockSensorReader, SensorReading
from edge.web_ui import create_edge_ui_app


def _write_dummy_wav(path: Path, seconds: float = 0.5, sr: int = 16000) -> Path:
    n = int(seconds * sr)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{n}h", *([0] * n)))
    return path


def test_gateway_automation_and_mqtt_command(tmp_path: Path, monkeypatch):
    settings = EdgeSettings(
        hardware_mode="mock",
        mqtt_enabled=False,
        stt_backend="mock",
        temp_high_c=30.0,
        temp_low_c=27.0,
        light_low_lux=150.0,
        light_high_lux=250.0,
    )
    mock_sensors = MockSensorReader(SensorReading(temperature=32.0, humidity=60.0, light_lux=100.0))
    gw = SmartRoomGateway(settings, sensors=mock_sensors)
    published = []
    monkeypatch.setattr(gw.http_client, 'post_voice_result', lambda payload: published.append(payload) or True)
    monkeypatch.setattr(gw.http_client, 'post_benchmark', lambda payload: True)

    # Tick triggers automation -> both fan & led ON
    gw.tick_once()
    state = gw.actuators.get_state()
    assert state.fan is True
    assert state.led is True

    # Remote command turns fan OFF
    gw.handle_mqtt_command(
        {"command_id": "cmd-1", "action": "set_device", "target": "fan", "value": False, "source": "mobile"}
    )
    assert gw.actuators.get_state().fan is False

    # Edge voice inference (mock STT returns "bật quạt") turns fan back ON
    wav = _write_dummy_wav(tmp_path / "cmd.wav")
    res = gw.process_voice_file(wav, mode="edge")
    assert res["valid"] is True
    assert res["intent"] == "turn_on_fan"
    assert res["network_bytes"] == 0
    assert gw.actuators.get_state().fan is True
    assert len(published) == 1
    assert published[0]['transcript'] == res['transcript']
    assert published[0]['parsed_intent']['intent'] == 'turn_on_fan'
    assert published[0]['executed'] is True


def test_voice_upload_recognition_only_does_not_control_hardware(tmp_path, monkeypatch):
    settings = EdgeSettings(hardware_mode='mock', mqtt_enabled=False, stt_backend='mock')
    gateway = SmartRoomGateway(settings)
    published = []
    monkeypatch.setattr(gateway.http_client, 'post_voice_result', lambda data: published.append(data) or True)
    monkeypatch.setattr(gateway.http_client, 'post_benchmark', lambda data: True)
    audio = _write_dummy_wav(tmp_path / 'command.wav').read_bytes()
    with TestClient(create_edge_ui_app(gateway)) as client:
        assert client.get('/api/edge/voice/capabilities').json()['recognition_only'] is True
        result = client.post('/api/edge/voice/upload', files={'file': ('command.wav', audio, 'audio/wav')}, data={'mode': 'edge', 'execute': 'false'})
        assert result.status_code == 200
        assert result.json()['intent'] == 'turn_on_fan'
        assert result.json()['executed'] is False
        assert gateway.actuators.get_state().fan is False
        assert published[-1]['executed'] is False
        assert client.post('/api/edge/voice/upload', files={'file': ('empty.wav', b'', 'audio/wav')}).status_code == 400
        assert client.post('/api/edge/voice/upload', files={'file': ('bad.wav', b'not audio', 'audio/wav')}, data={'execute': 'false'}).status_code == 400
        assert client.post('/api/edge/voice/upload', files={'file': ('command.wav', audio, 'audio/wav')}, data={'mode': 'invalid'}).status_code == 422
        default_result = client.post('/api/edge/voice/upload', files={'file': ('command.wav', audio, 'audio/wav')}, data={'mode': 'edge'})
        assert default_result.json()['executed'] is True
        assert gateway.actuators.get_state().fan is True


def test_server_mode_runs_edge_cnn_hint_before_offloading(tmp_path, monkeypatch):
    settings = EdgeSettings(hardware_mode='mock', mqtt_enabled=False, stt_backend='mock')
    gateway = SmartRoomGateway(settings)
    captured = {}
    monkeypatch.setattr(gateway.ai_router.lang_id, 'predict', lambda wav: ('vi', 0.94))

    def fake_send(wav_path, device_id, language_hint=None, execute=False):
        captured['language_hint'] = language_hint
        return {
            'transcript': 'bật quạt',
            'detected_language': language_hint or 'vi',
            'language_source': 'cnn+whisper',
            'language_confidence': 0.94,
            'parsed_intent': {'intent': 'turn_on_fan', 'valid': True, 'confidence': 0.92},
            'inference_latency_ms': 120.0,
            'response_text': 'Đã gửi lệnh bật quạt.',
        }

    monkeypatch.setattr(gateway.ai_router.http_client, 'send_voice_audio', fake_send)
    monkeypatch.setattr(gateway.http_client, 'post_voice_result', lambda data: True)
    monkeypatch.setattr(gateway.http_client, 'post_benchmark', lambda data: True)

    wav = _write_dummy_wav(tmp_path / 'cmd.wav')
    res = gateway.process_voice_file(wav, mode='server', execute=False)
    assert captured['language_hint'] == 'vi'
    assert res['mode'] == 'server'
    assert res['language'] == 'vi'
