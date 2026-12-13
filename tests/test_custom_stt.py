import json
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from edge.ai.custom_stt.features import log_mel
from edge.ai.custom_stt.model import AcousticModel
from edge.ai.custom_stt.tokenizer import BILINGUAL_TOKENS, TOKENS, decode, encode, greedy, normalize
from edge.ai.engine import InferenceRouter
from edge.ai.stt_edge import CustomONNXSTTEngine, EdgeSTTResult
from edge.config import EdgeSettings

def wav(path, silent=False):
    x = np.zeros(16000, dtype='<i2') if silent else (np.sin(np.arange(16000) * .1) * 10000).astype('<i2')
    with wave.open(str(path), 'wb') as f:
        f.setparams((1, 2, 16000, len(x), 'NONE', 'not compressed'))
        f.writeframes(x.tobytes())

def test_preprocess_and_lengths():
    assert log_mel(np.zeros(16000, dtype=np.float32)).shape == (98, 80)
    model = AcousticModel().eval()
    for length in [5, 40, 97, 101]:
        with torch.no_grad():
            assert model(torch.zeros(2, length, 80)).shape[1] == model.output_lengths(torch.tensor(length))

def test_ctc_collapse():
    assert decode([2, 2, 0, 2, 1, 3]) == 'aa b'
    assert encode('A B!') == [2, 1, 3]
    logits = np.full((3, len(TOKENS)), -10.0)
    logits[0, 2] = logits[1, 2] = logits[2, 0] = 10
    assert greedy(logits)[0] == 'a'

def test_vietnamese_text_and_vocab():
    text = 'Bật quạt, nhiệt độ bao nhiêu?'
    normalized = normalize(text)
    assert normalized == 'bật quạt nhiệt độ bao nhiêu'
    assert ''.join(BILINGUAL_TOKENS[i] for i in encode(text, BILINGUAL_TOKENS)) == normalized
    with pytest.raises(ValueError):
        encode(text, TOKENS)

def test_silence_does_not_load_model(tmp_path):
    path = tmp_path / 'silence.wav'; wav(path, True)
    result = CustomONNXSTTEngine(EdgeSettings()).transcribe(path)
    assert result.text == '' and result.language == 'unknown'

def test_low_confidence_rejected(tmp_path, monkeypatch):
    path = tmp_path / 'voice.wav'; wav(path)
    class Session:
        def get_inputs(self): return [SimpleNamespace(name='features')]
        def run(self, *_): return [np.zeros((1, 8, len(TOKENS)), np.float32)]
    engine = CustomONNXSTTEngine(EdgeSettings(custom_stt_min_confidence=.9))
    engine._tokens = TOKENS
    monkeypatch.setattr(engine, '_ensure_model', lambda: Session())
    assert engine.transcribe(path).text == ''

def test_hybrid_routes_and_falls_back(tmp_path, monkeypatch):
    path = tmp_path / 'sample.wav'; wav(path)
    router = InferenceRouter(EdgeSettings(stt_backend='hybrid_onnx', cnn_model_path=''), None)
    monkeypatch.setattr(router.lang_id, 'predict', lambda _: ('en', .99))
    monkeypatch.setattr(router.custom_stt, 'transcribe', lambda *a, **k: EdgeSTTResult('turn on the fan', 'en', 0, 'custom_onnx', .9))
    result = router.run_audio(path)
    assert result.intent == 'turn_on_fan' and result.language_source == 'custom_onnx'
    monkeypatch.setattr(router.lang_id, 'predict', lambda _: ('vi', .99))
    monkeypatch.setattr(router.stt, 'transcribe', lambda *a, **k: EdgeSTTResult('bật quạt', 'vi', .9))
    assert router.run_audio(path).intent == 'turn_on_fan'
    monkeypatch.setattr(router.lang_id, 'predict', lambda _: ('en', .99))
    monkeypatch.setattr(router.custom_stt, 'transcribe', lambda *a, **k: EdgeSTTResult('', 'unknown', 0, 'custom_onnx'))
    assert router.run_audio(path).intent == 'turn_on_fan'

def test_generated_splits_disjoint():
    from scripts.prepare_custom_stt_data import VOICES, make_splits
    splits = make_splits(200, 42)
    assert sum(map(len, splits.values())) == 200
    assert all(not (set(VOICES[a]) & set(VOICES[b])) for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')])
    groups = [{x[0] for x in splits[key]} for key in ('train', 'val', 'test')]
    assert all(not (groups[a] & groups[b]) for a, b in [(0, 1), (0, 2), (1, 2)])
    assert all(t.startswith('hey room could you ') or t.endswith(' for me right now') for t, _ in splits['test'])

def test_custom_mode_routes_to_ctc(tmp_path, monkeypatch):
    path = tmp_path / 'sample.wav'; wav(path)
    router = InferenceRouter(EdgeSettings(stt_backend='custom_onnx', cnn_model_path=''), None)
    monkeypatch.setattr(router.lang_id, 'predict', lambda _: (None, 0.0))
    monkeypatch.setattr(router.custom_stt, 'transcribe', lambda *a, **k: EdgeSTTResult('turn off the fan', 'en', 0, 'custom_onnx', .9))
    result = router.run_audio(path)
    assert result.intent == 'turn_off_fan'
    assert result.language_source == 'custom_onnx'

def test_bilingual_hybrid_routes_vietnamese(tmp_path, monkeypatch):
    path = tmp_path / 'sample.wav'; wav(path)
    router = InferenceRouter(EdgeSettings(stt_backend='hybrid_onnx', custom_stt_languages='en,vi', cnn_model_path=''), None)
    monkeypatch.setattr(router.lang_id, 'predict', lambda _: ('vi', .98))
    monkeypatch.setattr(router.custom_stt, 'transcribe', lambda *a, **k: EdgeSTTResult('bật quạt', k['language_hint'], 0, 'custom_onnx', .9))
    result = router.run_audio(path)
    assert result.language == 'vi' and result.intent == 'turn_on_fan'

def test_common_voice_eval_conversion(tmp_path, monkeypatch):
    import shutil
    import sys
    if not shutil.which('ffmpeg'):
        pytest.skip('ffmpeg is required')
    from scripts.prepare_common_voice_eval import main
    manifests = tmp_path / 'fleurs'
    manifests.mkdir()
    for name in ('train', 'val', 'test'):
        (manifests / f'{name}.jsonl').write_text(json.dumps({'text': 'exclude this sentence'}) + '\n', encoding='utf8')
    for lang, phrase in [('en', 'hello room'), ('vi', 'xin chào bạn')]:
        folder = tmp_path / lang
        (folder / 'clips').mkdir(parents=True)
        wav(folder / 'clips' / 'sample.wav')
        (folder / 'test.tsv').write_text(f'client_id\tpath\tsentence\nspk\tsample.wav\t{phrase}\n', encoding='utf8')
    output = tmp_path / 'external'
    monkeypatch.setattr(sys, 'argv', ['prepare_common_voice_eval.py', '--en', str(tmp_path / 'en'), '--vi', str(tmp_path / 'vi'), '--fleurs-manifests', str(manifests), '--output', str(output), '--per-language', '1'])
    main()
    rows = [json.loads(line) for line in (output / 'test.jsonl').read_text(encoding='utf8').splitlines()]
    assert [r['language'] for r in rows] == ['en', 'vi']
    assert rows[1]['text'] == 'xin chào bạn'

def test_onnx_parity(tmp_path):
    pytest.importorskip('onnx')
    ort = pytest.importorskip('onnxruntime')
    model = AcousticModel().eval()
    sample = torch.randn(1, 67, 80)
    target = tmp_path / 'model.onnx'
    torch.onnx.export(model, sample, str(target), input_names=['features'], output_names=['logits'], dynamic_axes={'features': {0:'batch', 1:'time'}, 'logits': {0:'batch', 1:'time'}}, opset_version=17, dynamo=False)
    session = ort.InferenceSession(str(target), providers=['CPUExecutionProvider'])
    for shape in [(1, 67, 80), (2, 83, 80)]:
        x = torch.randn(*shape)
        with torch.no_grad(): expected = model(x).numpy()
        actual = session.run(None, {'features': x.numpy()})[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)
        assert [greedy(y)[0] for y in actual] == [greedy(y)[0] for y in expected]
