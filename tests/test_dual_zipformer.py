import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from edge.ai.engine import InferenceRouter
from edge.ai.stt_edge import EdgeSTTResult
from edge.ai.sherpa_stt import EnglishZipformerSTT, VietnameseZipformerSTT
from edge.config import EdgeSettings


@pytest.fixture
def audio(tmp_path):
    p = tmp_path / 'voice.wav'
    samples = (np.sin(np.arange(16000) * .1) * 10000).astype('<i2')
    with wave.open(str(p), 'wb') as f:
        f.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        f.writeframes(samples.tobytes())
    return p


def router(**kw):
    return InferenceRouter(EdgeSettings(stt_backend='dual_zipformer', cnn_model_path='', **kw), None)


def test_english_routes_and_never_executes(audio, monkeypatch):
    r = router()
    monkeypatch.setattr(r.lang_id, 'predict', lambda _: ('en', .99))
    monkeypatch.setattr(r.sherpa_en, 'transcribe', lambda *a: EdgeSTTResult('turn on the fan', 'en', 0, 'sherpa_en'))
    result = r.run_audio(audio)
    assert result.intent == 'turn_on_fan' and result.language == 'en'
    assert result.valid and result.parser_valid and result.would_execute and not result.execution_allowed


def test_vi_missing_local_fallback_and_ja(audio, tmp_path, monkeypatch):
    r = router()
    monkeypatch.setattr(r.stt, 'transcribe', lambda *a: EdgeSTTResult('turn on the fan', a[1], .9))
    for language in ('vi', 'ja'):
        monkeypatch.setattr(r.lang_id, 'predict', lambda _, lang=language: (lang, .99))
        result = r.run_audio(audio)
        assert result.language == language and not result.execution_allowed
    with pytest.raises(FileNotFoundError):
        VietnameseZipformerSTT(str(tmp_path))._ensure_model()


def test_low_confidence_hint_conflict_and_unknown_reject(audio, monkeypatch):
    r = router()
    monkeypatch.setattr(r.lang_id, 'predict', lambda _: ('en', .2))
    assert r.run_audio(audio).language == 'unknown'
    monkeypatch.setattr(r.lang_id, 'predict', lambda _: ('en', .99))
    assert not r.run_audio(audio, language_hint='vi').execution_allowed
    assert r.run_audio(audio, language_hint='pt').transcript == ''


def test_missing_model_and_corrupt_audio(audio, tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        EnglishZipformerSTT(str(tmp_path))._ensure_model()
    r = router(stt_fallback_backend='reject')
    monkeypatch.setattr(r.lang_id, 'predict', lambda _: ('en', .99))
    assert r.run_audio(audio).transcript == ''
    bad = tmp_path / 'bad.wav'; bad.write_bytes(b'not audio')
    with pytest.raises(ValueError): r.run_audio(bad)


def test_concurrent_limit(audio, monkeypatch):
    r = router(stt_max_concurrent=1)
    monkeypatch.setattr(r.lang_id, 'predict', lambda _: ('en', .99))
    current = [0, 0]; lock = threading.Lock()
    def infer(*_):
        with lock:
            current[0] += 1; current[1] = max(current)
        time.sleep(.03)
        with lock: current[0] -= 1
        return EdgeSTTResult('hello', 'en', 0, 'sherpa_en')
    monkeypatch.setattr(r.sherpa_en, 'transcribe', infer)
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert len(list(pool.map(lambda _: r.run_audio(audio), range(4)))) == 4
    assert current[1] == 1


def test_english_lazy_init_once_and_decode(audio, tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    calls = []
    class Stream:
        def accept_waveform(self, rate, samples): assert rate == 16000
        def input_finished(self): pass
    class Recognizer:
        def create_stream(self): return Stream()
        def is_ready(self, stream): return False
        def get_result(self, stream): return 'turn on the fan'
    def factory(**kwargs):
        calls.append(kwargs); return Recognizer()
    monkeypatch.setitem(sys.modules, 'sherpa_onnx', SimpleNamespace(OnlineRecognizer=SimpleNamespace(from_transducer=factory)))
    for filename in EnglishZipformerSTT.filenames.values():
        (tmp_path / filename).write_bytes(b'x')
    engine = EnglishZipformerSTT(str(tmp_path))
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: engine.transcribe(audio).text, range(4)))
    assert results == ['turn on the fan'] * 4 and len(calls) == 1


def test_vietnamese_lazy_decode_and_route(audio, tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    calls = []
    class Stream:
        result = SimpleNamespace(text='bật quạt')
        def accept_waveform(self, rate, samples): assert rate == 16000
    class Recognizer:
        def create_stream(self): return Stream()
        def decode_stream(self, stream): pass
    def factory(**kwargs): calls.append(kwargs); return Recognizer()
    monkeypatch.setitem(sys.modules, 'sherpa_onnx', SimpleNamespace(OfflineRecognizer=SimpleNamespace(from_transducer=factory)))
    for filename in VietnameseZipformerSTT.filenames.values():
        (tmp_path / filename).write_bytes(b'x')
    r = router(stt_vi_model_path=str(tmp_path))
    monkeypatch.setattr(r.lang_id, 'predict', lambda _: ('vi', .99))
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: r.run_audio(audio), range(4)))
    assert len(calls) == 1 and all(x.language_source == 'sherpa_vi' for x in results)
    assert all(x.parser_valid and not x.execution_allowed for x in results)


def test_server_mode_skips_local_cnn(audio, monkeypatch):
    r = router()
    monkeypatch.setattr(r.lang_id, 'predict', lambda _: pytest.fail('server mode ran local CNN'))
    marker = object()
    monkeypatch.setattr(r, '_run_server', lambda *a, **k: marker)
    assert r.run_audio(audio, mode='server') is marker


def test_model_error_never_calls_cloud_when_disabled(audio, monkeypatch):
    r = router(stt_fallback_backend='reject')
    monkeypatch.setattr(r.lang_id, 'predict', lambda _: ('en', .99))
    monkeypatch.setattr(r, '_run_server', lambda *a, **k: pytest.fail('unexpected cloud call'))
    assert not r.run_audio(audio).valid


def test_explicit_cloud_fallback_is_recognition_only(audio, monkeypatch):
    from edge.ai.engine import VoiceInferenceOutcome
    r = router(stt_fallback_backend='reject', stt_enable_cloud_fallback=True)
    monkeypatch.setattr(r.lang_id, 'predict', lambda _: ('en', .99))
    cloud = VoiceInferenceOutcome('server', 'turn on the fan', 'en', 'whisper', 'turn_on_fan',
        'fan', True, True, .9, 100, 100, 0, 0, 1)
    monkeypatch.setattr(r, '_run_server', lambda *a, **k: cloud)
    result = r.run_audio(audio)
    assert not result.execution_allowed and result.language_source == 'server_fallback'


def test_upload_contract_and_no_duplicate_actuation(audio, monkeypatch):
    from fastapi.testclient import TestClient
    from edge.gateway import SmartRoomGateway
    from edge.web_ui import create_edge_ui_app
    gateway = SmartRoomGateway(EdgeSettings(stt_backend='dual_zipformer', cnn_model_path='',
                                           hardware_mode='mock', mqtt_enabled=False))
    monkeypatch.setattr(gateway.http_client, 'post_voice_result', lambda _: True)
    monkeypatch.setattr(gateway.http_client, 'post_benchmark', lambda _: True)
    monkeypatch.setattr(gateway.ai_router.lang_id, 'predict', lambda _: ('en', .99))
    monkeypatch.setattr(gateway.ai_router.sherpa_en, 'transcribe',
        lambda *a: EdgeSTTResult('turn on the fan', 'en', 0, 'sherpa_en'))
    with TestClient(create_edge_ui_app(gateway)) as client:
        for execute in ('true', 'false'):
            response = client.post('/api/edge/voice/upload', files={'file': ('test.wav', audio.read_bytes(), 'audio/wav')},
                                   data={'mode': 'edge', 'execute': execute})
            assert response.status_code == 200
            result = response.json()
            assert result['transcript'] == 'turn on the fan'
            assert result['intent'] == 'turn_on_fan' and result['executed'] is False
            assert not gateway.actuators.get_state().fan


@pytest.mark.parametrize('language', ['en', 'ja'])
def test_hybrid_english_and_japanese_use_whisper(audio, monkeypatch, language):
    r = InferenceRouter(EdgeSettings(stt_backend='hybrid_specialist', cnn_model_path=''), None)
    monkeypatch.setattr(r.lang_id, 'predict', lambda _: (language, .99))
    monkeypatch.setattr(r.sherpa_en, 'transcribe', lambda *a: pytest.fail('English specialist must not run'))
    calls = []
    def whisper(path, hint):
        calls.append(hint)
        return EdgeSTTResult('turn on the fan', hint, .95)
    monkeypatch.setattr(r.stt, 'transcribe', whisper)
    result = r.run_audio(audio)
    assert calls == [language] and result.parser_valid and not result.execution_allowed


def test_hybrid_vietnamese_uses_specialist(audio, monkeypatch):
    r = InferenceRouter(EdgeSettings(stt_backend='hybrid_specialist', cnn_model_path=''), None)
    monkeypatch.setattr(r.lang_id, 'predict', lambda _: ('vi', .99))
    monkeypatch.setattr(r.stt, 'transcribe', lambda *a: pytest.fail('Whisper must not run'))
    monkeypatch.setattr(r.sherpa_vi, 'transcribe', lambda *a: EdgeSTTResult('bật quạt', 'vi', 0, 'sherpa_vi'))
    result = r.run_audio(audio)
    assert result.intent == 'turn_on_fan' and not result.execution_allowed


@pytest.mark.parametrize('text', ['do not turn on the fan', 'turn on and off the fan', 'hello'])
def test_ambiguous_and_negative_never_execute(audio, monkeypatch, text):
    r = router()
    monkeypatch.setattr(r.lang_id, 'predict', lambda _: ('en', .99))
    monkeypatch.setattr(r.sherpa_en, 'transcribe', lambda *a: EdgeSTTResult(text, 'en', 0, 'sherpa_en'))
    assert not r.run_audio(audio).execution_allowed
