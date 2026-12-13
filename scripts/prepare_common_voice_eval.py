"""Convert local Common Voice en/vi test splits to an evaluation-only manifest."""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import shutil
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edge.ai.custom_stt.tokenizer import normalize
from scripts.prepare_datasets import _bytes_to_16k_mono_pcm16, _pcm_wav_bytes

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--en', type=Path, required=True, help='Extracted English locale directory containing test.tsv and clips/')
    p.add_argument('--vi', type=Path, required=True, help='Extracted Vietnamese locale directory containing test.tsv and clips/')
    p.add_argument('--fleurs-manifests', type=Path, required=True)
    p.add_argument('--output', type=Path, default=ROOT / 'data/stt-common-voice')
    p.add_argument('--per-language', type=int, default=200)
    p.add_argument('--max-seconds', type=int, default=12)
    args = p.parse_args()
    if args.per_language < 1: p.error('--per-language must be positive')
    if not shutil.which('ffmpeg'): p.error('ffmpeg is required to decode Common Voice MP3')
    seen_text = set()
    for split in ('train', 'val', 'test'):
        file = args.fleurs_manifests / f'{split}.jsonl'
        for line in file.read_text(encoding='utf8').splitlines():
            if line.strip(): seen_text.add(normalize(json.loads(line)['text']))
    rows = []
    for lang, folder in [('en', args.en), ('vi', args.vi)]:
        count = 0
        with (folder / 'test.tsv').open(encoding='utf8', newline='') as stream:
            reader = csv.DictReader(stream, delimiter='\t', quoting=csv.QUOTE_NONE)
            if not {'path', 'sentence'}.issubset(reader.fieldnames or []):
                raise ValueError(f'Missing path/sentence columns: {folder / "test.tsv"}')
            for item in reader:
                text = normalize(item['sentence'])
                if not text or text in seen_text or any(c.isdigit() for c in item['sentence']): continue
                name = Path(item['path']).name
                clip = folder / 'clips' / name
                if not clip.is_file(): continue
                pcm = _bytes_to_16k_mono_pcm16(clip.read_bytes(), ffmpeg_bin=shutil.which('ffmpeg'), trim_silence=False)
                if pcm is None or not (16000 <= pcm.size <= args.max_seconds * 16000): continue
                data = _pcm_wav_bytes(pcm, sample_rate=16000)
                digest = hashlib.sha256(data).hexdigest()
                wav_path = args.output.resolve() / 'audio' / lang / f'{digest[:24]}.wav'
                wav_path.parent.mkdir(parents=True, exist_ok=True)
                if not wav_path.exists(): wav_path.write_bytes(data)
                rows.append({'audio': str(wav_path), 'text': text, 'language': lang, 'source': 'common_voice_test', 'speaker': item.get('client_id', ''), 'original_file': name})
                seen_text.add(text)
                count += 1
                if count % 50 == 0 or count == args.per_language: print(f'{lang}: {count}/{args.per_language}', flush=True)
                if count >= args.per_language: break
        if not count: raise RuntimeError(f'No usable samples for {lang} at {folder}')
        if count < args.per_language: print(f'Warning: only {count} usable {lang} samples', flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / 'test.jsonl'
    target.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf8')
    print(f'Wrote evaluation-only manifest: {target}', flush=True)

if __name__ == '__main__':
    main()
