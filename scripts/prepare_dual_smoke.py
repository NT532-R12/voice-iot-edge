"""Create a small TTS regression manifest and reproducible noisy copies, not a human test set."""
import argparse
import json
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_datasets import SMART_ROOM_COMMANDS

INTENTS = {'turn_on_fan': ('turn_on_fan', 'fan', True), 'turn_off_fan': ('turn_off_fan', 'fan', False),
           'turn_on_led': ('turn_on_led', 'led', True), 'turn_off_led': ('turn_off_led', 'led', False),
           'query_temp': ('query_temperature', None, None), 'query_humidity': ('query_humidity', None, None),
           'query_status': ('query_device_status', None, None)}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT / 'reports/dual-workstation')
    args = p.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42); rows = []
    for stem, lang, _, text in SMART_ROOM_COMMANDS:
        path = ROOT / 'test_audio' / (stem + '.wav')
        key = stem.split('_', 2)[2]; intent, target, value = INTENTS[key]
        row = {'audio': str(path), 'text': text, 'language': lang, 'intent': intent,
               'target': target, 'value': value, 'condition': 'clean_tts'}
        rows.append(row)
        if stem in {'vi_01_turn_on_fan', 'en_05_query_temp'}:
            with wave.open(str(path), 'rb') as f:
                params = f.getparams(); audio = np.frombuffer(f.readframes(f.getnframes()), dtype='<i2').astype(np.float64)
            rms = np.sqrt(np.mean(audio * audio))
            noise = rng.normal(0, rms / (10 ** (10 / 20)), len(audio))
            mixed = np.clip(audio + noise, -32768, 32767).astype('<i2')
            dst = out / (stem + '_noise_snr10.wav')
            with wave.open(str(dst), 'wb') as f:
                f.setparams(params); f.writeframes(mixed.tobytes())
            rows.append({**row, 'audio': str(dst), 'condition': 'synthetic_noise_nominal_10db'})
    manifest = out / 'smoke-manifest.jsonl'
    manifest.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf8')
    print(f'{len(rows)} rows: {manifest}')

if __name__ == '__main__': main()
