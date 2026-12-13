import sys
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from edge.ai.stt_edge import EdgeSpeechToText
from edge.config import EdgeSettings


def test_concurrent_requests_load_one_edge_model(monkeypatch):
    created = []

    def load(*args, **kwargs):
        time.sleep(0.05)
        model = object()
        created.append(model)
        return model

    monkeypatch.setitem(sys.modules, 'faster_whisper', SimpleNamespace(WhisperModel=load))
    engine = EdgeSpeechToText(EdgeSettings())
    with ThreadPoolExecutor(max_workers=8) as pool:
        models = list(pool.map(lambda _: engine._ensure_model(), range(8)))
    assert len(created) == 1
    assert all(model is created[0] for model in models)
