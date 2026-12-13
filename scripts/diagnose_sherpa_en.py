"""Compare Sherpa streaming settings on the six English TTS regression clips."""
import csv
import math
import sys
import time
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_dual_zipformer import error_counts
from scripts.prepare_datasets import SMART_ROOM_COMMANDS


def main():
    model = ROOT / 'models/sherpa-en'
    args = dict(tokens=str(model/'tokens.txt'), encoder=str(model/'encoder-epoch-99-avg-1.int8.onnx'),
                decoder=str(model/'decoder-epoch-99-avg-1.int8.onnx'),
                joiner=str(model/'joiner-epoch-99-avg-1.int8.onnx'), num_threads=2,
                sample_rate=16000, feature_dim=80, provider='cpu')
    rows = []
    for method in ('greedy_search', 'modified_beam_search'):
        recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(**args, decoding_method=method)
        for stem, lang, _, reference in SMART_ROOM_COMMANDS:
            if lang != 'en': continue
            path = ROOT/'test_audio'/f'{stem}.wav'
            with wave.open(str(path), 'rb') as f:
                assert (f.getnchannels(), f.getsampwidth(), f.getframerate()) == (1, 2, 16000)
                audio = np.frombuffer(f.readframes(f.getnframes()), dtype='<i2').astype(np.float32) / 32768
            amplitude = float(np.max(np.abs(audio)))
            nonzero = np.flatnonzero(np.abs(audio) > .01)
            onset_ms = float(nonzero[0] / 16) if len(nonzero) else None
            for lead_ms in (0, 200, 500, 1000):
                for chunk_ms in (0, 100):
                    samples = np.concatenate([np.zeros(16*lead_ms, dtype=np.float32), audio,
                                              np.zeros(10560, dtype=np.float32)])
                    t = time.perf_counter(); stream = recognizer.create_stream()
                    chunk = len(samples) if not chunk_ms else 16*chunk_ms
                    for start in range(0, len(samples), chunk):
                        stream.accept_waveform(16000, samples[start:start+chunk])
                        if chunk_ms:
                            while recognizer.is_ready(stream): recognizer.decode_stream(stream)
                    stream.input_finished()
                    while recognizer.is_ready(stream): recognizer.decode_stream(stream)
                    text = recognizer.get_result(stream)
                    we, wc, ce, cc = error_counts(reference, text)
                    rows.append(dict(file=path.name, method=method, lead_ms=lead_ms, chunk_ms=chunk_ms,
                        source_onset_ms=onset_ms, peak=amplitude, reference=reference, transcript=text,
                        word_errors=we, words=wc, char_errors=ce, chars=cc, elapsed_ms=(time.perf_counter()-t)*1000))
    out = ROOT/'reports/stt-lid-optimization'; out.mkdir(parents=True, exist_ok=True)
    with (out/'english-settings.csv').open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    for method in ('greedy_search', 'modified_beam_search'):
        for lead in (0, 200, 500, 1000):
            for chunk in (0, 100):
                group = [r for r in rows if r['method']==method and r['lead_ms']==lead and r['chunk_ms']==chunk]
                print(method, lead, chunk, 'WER', round(sum(r['word_errors'] for r in group)/sum(r['words'] for r in group), 3),
                      'examples', [group[0]['transcript'],group[4]['transcript']], flush=True)

if __name__ == '__main__': main()
