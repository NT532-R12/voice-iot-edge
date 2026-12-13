"""Recognition-only benchmark; manifest JSONL: audio, text, language, optional intent/target/value."""
import argparse
import csv
import json
import statistics
import sys
import threading
import time
import wave
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import psutil
import httpx
from edge.ai.custom_stt.metrics import distance
from edge.ai.engine import InferenceRouter
from edge.ai.intent_parser import parse_intent_edge
from edge.ai.sherpa_stt import EnglishZipformerSTT, VietnameseZipformerSTT
from edge.ai.stt_edge import EdgeSpeechToText
from edge.config import EdgeSettings

def error_counts(reference, hypothesis):
    def norm(text):
        text = unicodedata.normalize('NFC', text.lower())
        return ' '.join(''.join(c if c.isalnum() or unicodedata.category(c).startswith('M') else ' ' for c in text).split())
    ref, hyp = norm(reference), norm(hypothesis)
    return distance(ref.split(), hyp.split()), len(ref.split()), distance(ref, hyp), len(ref)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--model', choices=['whisper', 'en', 'en-alt', 'vi', 'dual', 'hybrid', 'baseline', 'oracle', 'server'], required=True)
    p.add_argument('--backend-url', default='http://localhost:8000')
    p.add_argument('--en-model', default='./models/sherpa-en')
    p.add_argument('--vi-model', default='./models/sherpa-vi')
    p.add_argument('--cnn-model', default='./models/language_cnn_model.pt')
    p.add_argument('--threads', type=int, choices=[1, 2, 4], default=2)
    p.add_argument('--preload', action='store_true')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    samples = [json.loads(line) for line in args.manifest.read_text(encoding='utf8').splitlines() if line.strip()]
    if args.model in ('en', 'en-alt', 'vi'):
        samples = [s for s in samples if s.get('language') == ('en' if args.model == 'en-alt' else args.model)]
    if not samples: raise SystemExit('No matching samples in manifest')
    backend = {'hybrid': 'hybrid_specialist', 'baseline': 'faster_whisper'}.get(args.model, 'dual_zipformer')
    cfg = EdgeSettings(stt_backend=backend, stt_en_model_path=args.en_model,
                       stt_vi_model_path=args.vi_model, stt_num_threads=args.threads,
                       cnn_model_path=args.cnn_model,
                       stt_preload_models=args.preload, stt_fallback_backend='reject', mqtt_enabled=False)
    start = time.perf_counter()
    if args.model in ('dual', 'hybrid', 'baseline'):
        engine = InferenceRouter(cfg, None)
        if args.model == 'baseline':
            # Preserve baseline routing, while fixing Whisper CPU threads and offline cache.
            engine.stt = EdgeSpeechToText(cfg.model_copy(update={'stt_backend': 'hybrid_specialist'}))
    elif args.model == 'oracle':
        engine = (VietnameseZipformerSTT(args.vi_model, args.threads), EdgeSpeechToText(cfg))
        engine[0]._ensure_model(); engine[1]._ensure_model()
    elif args.model == 'whisper':
        engine = EdgeSpeechToText(cfg); engine._ensure_model()
    elif args.model in ('en', 'en-alt'):
        engine = EnglishZipformerSTT(args.en_model, args.threads)
        if args.model == 'en-alt':
            stem='epoch-99-avg-1-chunk-16-left-64.int8.onnx'
            engine.filenames={'encoder':'encoder-'+stem, 'decoder':'decoder-'+stem,
                              'joiner':'joiner-'+stem, 'tokens':'tokens.txt'}
        engine._ensure_model()
    elif args.model == 'vi':
        engine = VietnameseZipformerSTT(args.vi_model, args.threads); engine._ensure_model()
    else: engine = None
    init_ms = (time.perf_counter() - start) * 1000
    proc = psutil.Process(); stop = threading.Event(); peak = [proc.memory_info().rss]
    def sample_ram():
        while not stop.wait(.05):
            peak[0] = max(peak[0], proc.memory_info().rss)
    sampler = threading.Thread(target=sample_ram, daemon=True); sampler.start()
    rows = []
    proc.cpu_percent(None)
    try:
        for item in samples:
            path = Path(item['audio'])
            if not path.is_absolute(): path = args.manifest.parent / path
            with wave.open(str(path), 'rb') as f: duration = f.getnframes() / f.getframerate()
            expected_lang = item.get('language', '')
            t0 = time.perf_counter(); cnn_ms = stt_ms = None; error = ''
            lid_language = ''; lid_confidence = None; language_source = ''
            try:
                if args.model in ('dual', 'hybrid', 'baseline'):
                    out = engine.run_audio(path, mode='edge')
                    text, detected = out.transcript, out.language
                    cnn_ms, stt_ms = out.cnn_latency_ms, out.stt_latency_ms
                    lid_language, lid_confidence, language_source = out.lid_language, out.lid_confidence, out.language_source
                    parser_valid, would_execute, execution_allowed = out.parser_valid, out.would_execute, False
                elif args.model == 'oracle':
                    if expected_lang not in ('vi', 'en', 'ja'): raise ValueError('unsupported oracle language')
                    chosen = engine[0] if expected_lang == 'vi' else engine[1]
                    result = chosen.transcribe(path, expected_lang)
                    text, detected = result.text, result.language
                    stt_ms = (time.perf_counter() - t0) * 1000
                elif args.model == 'server':
                    with path.open('rb') as f:
                        resp = httpx.post(args.backend_url.rstrip('/') + '/api/voice/command',
                            files={'file': (path.name, f, 'audio/wav')},
                            data={'execute': 'false', 'source': 'benchmark'}, timeout=180)
                    resp.raise_for_status(); payload = resp.json()
                    if payload.get('executed'): raise ValueError('Server unexpectedly executed command')
                    text, detected = payload['transcript'], payload['detected_language']
                    stt_ms = payload.get('inference_latency_ms')
                else:
                    result = engine.transcribe(path, expected_lang)
                    text, detected = result.text, result.language
                    stt_ms = (time.perf_counter() - t0) * 1000
            except Exception as exc:
                text, detected, error = '', 'unknown', repr(exc)
            elapsed = (time.perf_counter() - t0) * 1000
            parsed = parse_intent_edge(text, language_hint=detected)
            if args.model not in ('dual', 'hybrid') or error:
                parser_valid = parsed.valid
                would_execute = parsed.valid
                execution_allowed = False
            w, nw, c, nc = error_counts(item.get('text', ''), text)
            rows.append(dict(file=str(path), reference=item.get('text', ''), transcript=text,
                expected_language=expected_lang, detected_language=detected,
                cnn_language=lid_language, cnn_confidence=lid_confidence, language_source=language_source,
                expected_intent=item.get('intent', ''), intent=parsed.intent,
                expected_target=item.get('target', ''), target=parsed.target,
                expected_value=item.get('value', ''), value=parsed.action_value,
                parser_valid=parser_valid, would_execute=would_execute, execution_allowed=execution_allowed,
                cnn_ms=cnn_ms, stt_ms=stt_ms, elapsed_ms=elapsed,
                audio_seconds=duration, rtf=elapsed / (duration * 1000) if duration else '',
                word_errors=w, words=nw, char_errors=c, chars=nc, error=error))
    finally:
        stop.set(); sampler.join()
    times = [r['elapsed_ms'] for r in rows]
    labeled = [r for r in rows if r['expected_intent']]
    summary = {'model': args.model, 'n': len(rows), 'errors': sum(bool(r['error']) for r in rows),
        'init_ms': init_ms, 'mean_ms': statistics.mean(times),
        **{f'p{x}_ms': float(np.percentile(times, x)) for x in (50, 95, 99)},
        'wer': sum(r['word_errors'] for r in rows) / max(1, sum(r['words'] for r in rows)),
        'cer': sum(r['char_errors'] for r in rows) / max(1, sum(r['chars'] for r in rows)),
        # en/vi/whisper receive the ground-truth hint; this is not language detection.
        'language_accuracy': sum(r['expected_language'] == r['detected_language'] for r in rows) / len(rows) if args.model in ('dual', 'hybrid', 'baseline', 'server') else None,
        'raw_cnn_accuracy': sum(r['expected_language'] == r['cnn_language'] for r in rows) / len(rows) if args.model in ('dual', 'hybrid') else None,
        'intent_accuracy': sum(r['expected_intent'] == r['intent'] for r in labeled) / len(labeled) if labeled else None,
        'intent_target_value_accuracy': (sum(
            r['expected_intent'] == r['intent'] and
            ('target' not in sample or sample['target'] == r['target']) and
            ('value' not in sample or sample['value'] == r['value'])
            for r, sample in zip(rows, samples) if r['expected_intent']) / len(labeled)) if labeled else None,
        'first_request_ms': times[0],
        'warm_p95_ms': float(np.percentile(times[1:], 95)) if len(times) > 1 else None,
        'mean_rtf': statistics.mean(r['rtf'] for r in rows if r['rtf'] != '') if any(r['rtf'] != '' for r in rows) else None,
        'peak_process_rss_mb_sampled': peak[0] / 1048576, 'process_cpu_percent_last_interval': proc.cpu_percent(None)}
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'details.csv').open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(summary, indent=2))

if __name__ == '__main__': main()
