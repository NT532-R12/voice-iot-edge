"""Download limited FLEURS en/vi audio with matching transcripts, preserving official splits."""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import shutil
import sys
import tarfile
from pathlib import Path
import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edge.ai.custom_stt.features import read_wav
from edge.ai.custom_stt.tokenizer import BILINGUAL_TOKENS, encode, normalize
from scripts.prepare_datasets import _ChunkedReader, _bytes_to_16k_mono_pcm16, _pcm_wav_bytes

BASE = 'https://huggingface.co/datasets/google/fleurs/resolve/main/data'
LOCALES = {'en': 'en_us', 'vi': 'vi_vn'}
SPLITS = {'test': 'test', 'val': 'dev', 'train': 'train'}

def prepare(args):
    output = Path(args.output).resolve()
    counts = {'train': args.train_per_lang, 'val': args.val_per_lang, 'test': args.test_per_lang}
    if any(v < 1 for v in counts.values()):
        raise ValueError('Split sizes must be positive')
    manifests = {split: [] for split in SPLITS}
    # Reserve test then validation first: no exact normalized sentence may cross splits.
    text_owner = {}
    audio_owner = {}
    with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(120.0)) as client:
        for split, remote in SPLITS.items():
            for lang, locale in LOCALES.items():
                print(f'{lang}/{split}: downloading metadata', flush=True)
                response = client.get(f'{BASE}/{locale}/{remote}.tsv')
                response.raise_for_status()
                index = {}
                for row in csv.reader(io.StringIO(response.text), delimiter='\t', quoting=csv.QUOTE_NONE):
                    if len(row) < 4: continue
                    text = normalize(row[3])
                    if not text or any(c.isdigit() for c in row[3]): continue
                    index[Path(row[1]).name] = text
                url = f'{BASE}/{locale}/audio/{remote}.tar.gz'
                count = 0
                print(f'{lang}/{split}: streaming archive until {counts[split]} usable samples; may download the full archive if samples are filtered', flush=True)
                with client.stream('GET', url) as response:
                    response.raise_for_status()
                    stream = io.BufferedReader(_ChunkedReader(response.iter_bytes(chunk_size=65536)), buffer_size=65536)
                    with tarfile.open(fileobj=stream, mode='r|gz') as archive:
                        for member in archive:
                            if not member.isfile(): continue
                            name = Path(member.name).name
                            text = index.get(name)
                            if text is None: continue
                            if text_owner.get(text, split) != split: continue
                            file = archive.extractfile(member)
                            if file is None: continue
                            pcm = _bytes_to_16k_mono_pcm16(file.read(), ffmpeg_bin=shutil.which('ffmpeg'), trim_silence=False)
                            if pcm is None or not (16000 <= pcm.size <= args.max_seconds * 16000): continue
                            # Speed augmentation can shorten audio to 1/1.1 of its original length.
                            frames = 1 + (max(400, int(pcm.size / 1.1)) - 400) // 160
                            output_frames = ((frames + 1) // 2 + 1) // 2
                            labels = encode(text, BILINGUAL_TOKENS)
                            min_ctc_frames = len(labels) + sum(a == b for a, b in zip(labels, labels[1:]))
                            if output_frames < min_ctc_frames: continue
                            wav_bytes = _pcm_wav_bytes(pcm, sample_rate=16000)
                            digest = hashlib.sha256(wav_bytes).hexdigest()
                            if digest in audio_owner: continue
                            audio_owner[digest] = split
                            text_owner[text] = split
                            wav_path = output / 'audio' / split / lang / f'{digest[:24]}.wav'
                            wav_path.parent.mkdir(parents=True, exist_ok=True)
                            if not wav_path.exists(): wav_path.write_bytes(wav_bytes)
                            read_wav(wav_path)
                            manifests[split].append({'audio': str(wav_path), 'text': text, 'language': lang, 'source': 'google/fleurs', 'original_file': name, 'official_split': remote})
                            count += 1
                            if count % 50 == 0 or count == counts[split]:
                                print(f'{lang}/{split}: {count}/{counts[split]}', flush=True)
                            if count >= counts[split]: break
                if count < counts[split]:
                    print(f'Warning: {lang}/{split}: only {count} usable samples', flush=True)
                if count == 0:
                    raise RuntimeError(f'No usable audio matched metadata for {lang}/{split}')
    folder = output / 'manifests'
    folder.mkdir(parents=True, exist_ok=True)
    for split, rows in manifests.items():
        target = folder / f'{split}.jsonl'
        temp = target.with_suffix('.tmp')
        temp.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf8')
        temp.replace(target)
    print(f'Wrote manifests to {folder}', flush=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', default=str(ROOT / 'data/stt-fleurs'))
    p.add_argument('--train-per-lang', type=int, default=1500)
    p.add_argument('--val-per-lang', type=int, default=100)
    p.add_argument('--test-per-lang', type=int, default=100)
    p.add_argument('--max-seconds', type=int, default=12)
    prepare(p.parse_args())

if __name__ == '__main__':
    main()
