"""Benchmark selected STT backends on held-out WAVs; no downloads unless Whisper needs its model."""
import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path
import numpy as np
import psutil
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edge.ai.custom_stt.features import log_mel, read_wav
from edge.ai.custom_stt.metrics import error_counts
from edge.ai.custom_stt.tokenizer import TOKENS, greedy
from edge.ai.intent_parser import parse_intent_edge
from edge.ai.stt_edge import CustomONNXSTTEngine, EdgeSpeechToText
from edge.config import EdgeSettings

REGRESSION = [
    ('en_01_turn_on_fan.wav', 'please turn on the fan', 'turn_on_fan'),
    ('en_02_turn_off_fan.wav', 'switch off the fan now', 'turn_off_fan'),
    ('en_03_turn_on_led.wav', 'turn on the light', 'turn_on_led'),
    ('en_04_turn_off_led.wav', 'turn off the led', 'turn_off_led'),
    ('en_05_query_temp.wav', 'what is the temperature', 'query_temperature'),
    ('en_06_query_status.wav', 'what is the device status', 'query_device_status'),
]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', nargs='+', choices=['whisper', 'torch', 'onnx-fp32', 'onnx-int8'], default=['whisper', 'torch', 'onnx-fp32', 'onnx-int8'])
    p.add_argument('--manifest', default=str(ROOT / 'data/stt/manifests/test.jsonl'))
    p.add_argument('--artifacts', default=str(ROOT / 'artifacts/stt'))
    p.add_argument('--output', default=str(ROOT / 'reports/stt'))
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--skip-regression', action='store_true', help='Evaluate only the supplied manifest')
    args = p.parse_args()
    samples = [] if args.skip_regression else [{'audio': str(ROOT / 'test_audio' / f), 'text': text, 'intent': intent, 'set': 'regression', 'language': 'en'} for f, text, intent in REGRESSION]
    manifest = Path(args.manifest)
    if manifest.exists():
        for line in manifest.read_text(encoding='utf8').splitlines():
            if line.strip():
                item = json.loads(line); path = Path(item['audio'])
                item['audio'] = str(path if path.is_absolute() else manifest.parent / path)
                item['set'] = 'heldout_' + item.get('language', 'en'); samples.append(item)
    else:
        print(f'No held-out manifest at {manifest}; regression only', flush=True)
    if not samples: raise SystemExit('No benchmark samples')
    artifact = Path(args.artifacts)
    settings = EdgeSettings(custom_stt_threads=args.threads, custom_stt_min_confidence=0.0)
    rows, aggregates = [], []
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        started = time.perf_counter()
        try:
            if name == 'whisper':
                engine = EdgeSpeechToText(settings); engine._ensure_model()
                infer = lambda path, lang: engine.transcribe(path, lang).text
                model_file = None
            elif name == 'torch':
                import torch
                from edge.ai.custom_stt.model import AcousticModel
                model_file = artifact / 'best_model.pt'
                checkpoint = torch.load(model_file, map_location='cpu', weights_only=False)
                tokens = checkpoint['vocab']
                model = AcousticModel(vocab_size=len(tokens), **checkpoint['model_config']).eval()
                model.load_state_dict(checkpoint['model'])
                torch.set_num_threads(args.threads)
                def infer(path, lang):
                    with torch.no_grad(): logits = model(torch.from_numpy(log_mel(read_wav(path))[None])).numpy()[0]
                    return greedy(logits, tokens)[0]
            else:
                model_file = artifact / ('custom_stt_fp32.onnx' if name == 'onnx-fp32' else 'custom_stt_int8.onnx')
                cfg = EdgeSettings(custom_stt_model_path=str(model_file), custom_stt_vocab_path=str(artifact / 'vocab.json'), custom_stt_threads=args.threads, custom_stt_min_confidence=0.0)
                engine = CustomONNXSTTEngine(cfg); engine._ensure_model()
                infer = lambda path, lang: engine.transcribe(path, lang).text
            load_ms = (time.perf_counter() - started) * 1000
            # Separate first inference from initialization and exclude it from warm statistics.
            first_start = time.perf_counter(); infer(Path(samples[0]['audio']), samples[0].get('language', 'en'))
            first_ms = (time.perf_counter() - first_start) * 1000
            for item in samples:
                path = Path(item['audio']); duration = len(read_wav(path)) / 16000
                language = item.get('language', 'en')
                started = time.perf_counter(); text = infer(path, language); elapsed = (time.perf_counter() - started) * 1000
                w, nw, c, nc = error_counts(item['text'], text)
                intent = parse_intent_edge(text, language_hint=language).intent
                rows.append({'model': name, 'set': item['set'], 'file': str(path), 'reference': item['text'], 'transcript': text,
                             'intent_expected': item.get('intent', ''), 'intent_actual': intent, 'latency_ms': elapsed,
                             'audio_seconds': duration, 'rtf': elapsed / (duration * 1000), 'word_errors': w, 'words': nw, 'char_errors': c, 'chars': nc})
            for subset in sorted({r['set'] for r in rows if r['model'] == name}):
                subset_rows = [r for r in rows if r['model'] == name and r['set'] == subset]
                times = [r['latency_ms'] for r in subset_rows]
                labeled = [r for r in subset_rows if r['intent_expected']]
                aggregates.append({'model': name, 'set': subset, 'n': len(times), 'load_ms': round(load_ms, 2), 'first_ms': round(first_ms, 2),
                    'mean_ms': round(statistics.mean(times), 2), 'median_ms': round(statistics.median(times), 2), 'p95_ms': round(float(np.percentile(times, 95)), 2),
                    'mean_rtf': round(statistics.mean(r['rtf'] for r in subset_rows), 4), 'rss_mb': round(psutil.Process().memory_info().rss / 1048576, 2),
                    'model_mb': round(model_file.stat().st_size / 1048576, 2) if model_file else 'unknown',
                    'wer': round(sum(r['word_errors'] for r in subset_rows) / max(1, sum(r['words'] for r in subset_rows)), 4),
                    'cer': round(sum(r['char_errors'] for r in subset_rows) / max(1, sum(r['chars'] for r in subset_rows)), 4),
                    'intent_accuracy': round(sum(r['intent_expected'] == r['intent_actual'] for r in labeled) / len(labeled), 4) if labeled else 'unknown'})
        except Exception as exc:
            rows[:] = [row for row in rows if row['model'] != name]
            aggregates[:] = [row for row in aggregates if row['model'] != name]
            print(f'{name}: unavailable/failed: {exc}', file=sys.stderr, flush=True)
    if not aggregates: raise SystemExit('No model could be benchmarked')
    for filename, data in [('details.csv', rows), ('summary.csv', aggregates)]:
        with (out / filename).open('w', encoding='utf8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    headers = list(aggregates[0])
    text = '# STT benchmark\n\nEach row is a dataset subset. RSS is process RSS after evaluation and can include previous models. Model size excludes dependencies and cache.\n\n'
    text += '| ' + ' | '.join(headers) + ' |\n|' + '|'.join(['---'] * len(headers)) + '|\n'
    for row in aggregates: text += '| ' + ' | '.join(str(row[k]) for k in headers) + ' |\n'
    (out / 'summary.md').write_text(text, encoding='utf8')
    print(text)

if __name__ == '__main__':
    main()
