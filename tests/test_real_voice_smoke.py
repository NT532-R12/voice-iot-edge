"""Opt-in offline smoke test using the actual models, not mock transcription."""
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from edge.config import EdgeSettings
from edge.gateway import SmartRoomGateway
from edge.web_ui import create_edge_ui_app

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(os.getenv('RUN_REAL_VOICE_SMOKE') != '1', reason='opt-in real model smoke test')


def test_real_edge_wav_without_execution(monkeypatch):
    settings = EdgeSettings(_env_file=None, hardware_mode='mock', mqtt_enabled=False,
                            stt_backend='faster_whisper', whisper_model_size='tiny',
                            cnn_model_path=str(ROOT / 'models/language_cnn_model.pt'))
    gateway = SmartRoomGateway(settings)
    assert gateway.ai_router.lang_id._model is not None
    monkeypatch.setattr(gateway.http_client, 'post_voice_result', lambda _: True)
    monkeypatch.setattr(gateway.http_client, 'post_benchmark', lambda _: True)
    audio = (ROOT / 'test_audio/en_05_query_temp.wav').read_bytes()
    with TestClient(create_edge_ui_app(gateway)) as client:
        response = client.post('/api/edge/voice/upload', files={'file': ('sample.wav', audio, 'audio/wav')},
                               data={'mode': 'edge', 'execute': 'false'})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result['transcript']
    assert result['executed'] is False
    assert gateway.actuators.get_state().fan is False
