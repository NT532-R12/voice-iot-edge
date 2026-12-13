"""Optional end-to-end k6 checks against isolated local mock services."""

import os
import shutil
import socket
import sqlite3
import subprocess
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI

from edge.config import EdgeSettings
from edge.gateway import SmartRoomGateway
from edge.web_ui import create_edge_ui_app

ROOT = Path(__file__).resolve().parents[1]

K6_BINARY = os.environ.get('K6_BINARY') or shutil.which('k6')
pytestmark = pytest.mark.skipif(not K6_BINARY, reason='Set K6_BINARY to run the optional k6 integration tests')


@pytest.fixture
def start_server():
    active = []

    def start(app):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(('127.0.0.1', 0))
        listener.listen(128)
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, log_level='error', lifespan='on'))
        thread = threading.Thread(target=server.run, kwargs={'sockets': [listener]}, daemon=True)
        thread.start()
        active.append((server, thread, listener))
        for _ in range(100):
            if server.started:
                return f'http://127.0.0.1:{port}'
            time.sleep(0.05)
        raise RuntimeError('mock server did not start')

    yield start
    for server, thread, listener in active:
        server.should_exit = True
        thread.join(timeout=10)
        listener.close()


def run_k6(mode, url):
    return subprocess.run(
        [str(K6_BINARY), 'run', '--quiet', '--no-color',
         '-e', f'MODE={mode}', '-e', f'TARGET_URL={url}', '-e', 'DURATION=2s',
         '-e', 'VUS=2', '-e', 'SLEEP_SECONDS=0.1', '-e', 'TIMEOUT=5s',
         '-e', 'GRACEFUL_STOP=6s', '-e', 'WARMUP=1',
         str(ROOT / 'benchmarks/k6/voice_load_test.js')],
        cwd=ROOT, capture_output=True, text=True, timeout=40,
    )


def test_k6_edge_recognizes_without_actuating(start_server, monkeypatch):
    settings = EdgeSettings(hardware_mode='mock', mqtt_enabled=False, stt_backend='mock', cnn_model_path='missing-k6-model.pt')
    gateway = SmartRoomGateway(settings)
    monkeypatch.setattr(gateway.http_client, 'post_voice_result', lambda data: True)
    monkeypatch.setattr(gateway.http_client, 'post_benchmark', lambda data: True)
    result = run_k6('edge', start_server(create_edge_ui_app(gateway)))
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'voice_request_failed' in result.stdout
    assert gateway.actuators.get_state().fan is False
    assert gateway.actuators.get_state().led is False


def test_k6_server_uploads_without_executing(start_server, tmp_path, monkeypatch):
    backend = ROOT.parent / 'voice-iot-backend'
    if not (backend / 'app' / 'main.py').exists():
        pytest.skip('Sibling backend is required for this integration test')
    monkeypatch.syspath_prepend(str(backend))
    from app.config import Settings
    from app.main import create_app
    settings = Settings(mqtt_enabled=False, firebase_enabled=False, stt_backend='mock',
                        cnn_model_path='missing-k6-model.pt', database_path=str(tmp_path / 'smoke.db'))
    result = run_k6('server', start_server(create_app(settings)))
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'voice_request_failed' in result.stdout
    with sqlite3.connect(tmp_path / 'smoke.db') as conn:
        assert conn.execute('SELECT COUNT(*) FROM voice_logs').fetchone()[0] > 0
        assert conn.execute('SELECT COUNT(*) FROM voice_logs WHERE executed != 0').fetchone()[0] == 0
        assert conn.execute('SELECT COUNT(*) FROM command_logs').fetchone()[0] == 0


def test_k6_refuses_old_edge_before_upload(start_server):
    app = FastAPI()
    uploads = []

    @app.post('/api/edge/voice/upload')
    def upload():
        uploads.append(True)
        return {}

    result = run_k6('edge', start_server(app))
    assert result.returncode != 0
    assert 'does not advertise safe recognition-only uploads' in result.stderr
    assert not uploads
