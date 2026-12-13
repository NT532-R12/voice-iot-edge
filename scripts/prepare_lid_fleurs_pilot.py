"""Prepare a small 4-class pilot from official FLEURS splits, without fabricating speaker IDs.

FLEURS authors describe its official splits as speaker-disjoint; public per-speaker
IDs are unavailable, so this cannot independently verify individual speakers.
Unknown=French only is narrow, not representative open-set evaluation.
"""
import argparse
import csv
import io
import json
import sys
import tarfile
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_datasets import _ChunkedReader, _bytes_to_16k_mono_pcm16, _pcm_wav_bytes

REV = '70bb2e84b976b7e960aa89f1c648e09c59f894dd'
BASE = f'https://huggingface.co/datasets/google/fleurs/resolve/{REV}/data'
LOCALES = {'en': 'en_us', 'vi': 'vi_vn', 'ja': 'ja_jp', 'unknown': 'fr_fr'}
SPLITS = {'train': 'train', 'val': 'dev', 'test': 'test'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--existing', type=Path, default=ROOT/'data/stt-fleurs-run2/manifests')
    p.add_argument('--output', type=Path, default=ROOT/'data/lid-fleurs-pilot')
    p.add_argument('--train-count', type=int, default=100)
    p.add_argument('--eval-count', type=int, default=30)
    args = p.parse_args()
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        for split, remote in SPLITS.items():
            limit = args.train_count if split == 'train' else args.eval_count
            existing = [json.loads(x) for x in (args.existing/(split+'.jsonl')).read_text(encoding='utf8').splitlines() if x]
            rows = []
            for lang in ('en', 'vi'):
                subset = [x for x in existing if x.get('language') == lang and x.get('official_split') == remote][:limit]
                if len(subset) < limit: raise RuntimeError(f'insufficient existing {lang}/{split}')
                for x in subset:
                    if not Path(x['audio']).is_file(): raise FileNotFoundError(x['audio'])
                    rows.append({'audio': x['audio'], 'language': lang, 'source': 'google/fleurs',
                                 'source_locale': LOCALES[lang], 'official_split': remote,
                                 'original_file': x['original_file'], 'speaker_id': None,
                                 'text': x['text']})
            for lang in ('ja', 'unknown'):
                locale = LOCALES[lang]
                print(f'{split} {lang} metadata', flush=True)
                resp = client.get(f'{BASE}/{locale}/{remote}.tsv'); resp.raise_for_status()
                meta = {Path(row[1]).name: row for row in csv.reader(io.StringIO(resp.text), delimiter='\t', quoting=csv.QUOTE_NONE) if len(row) >= 4}
                count = 0
                with client.stream('GET', f'{BASE}/{locale}/audio/{remote}.tar.gz') as response:
                    response.raise_for_status()
                    stream = io.BufferedReader(_ChunkedReader(response.iter_bytes(chunk_size=65536)), buffer_size=65536)
                    with tarfile.open(fileobj=stream, mode='r|gz') as archive:
                        for member in archive:
                            name = Path(member.name).name
                            if not member.isfile() or name not in meta: continue
                            f = archive.extractfile(member)
                            pcm = _bytes_to_16k_mono_pcm16(f.read(), ffmpeg_bin=None, trim_silence=False) if f else None
                            if pcm is None or len(pcm) < 16000: continue
                            path = output/'audio'/split/lang/name; path.parent.mkdir(parents=True, exist_ok=True)
                            if not path.exists(): path.write_bytes(_pcm_wav_bytes(pcm))
                            row = meta[name]
                            rows.append({'audio': str(path), 'language': lang, 'source': 'google/fleurs',
                                'source_locale': locale, 'official_split': remote, 'original_file': name,
                                'speaker_id': None, 'sentence_id': row[0], 'text': row[3]})
                            count += 1
                            if count >= limit: break
                print(f'{split} {lang}: {count}/{limit}', flush=True)
                if count < limit: raise RuntimeError('insufficient downloaded audio')
            target = output/'manifests'/f'{split}.jsonl'; target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists(): raise FileExistsError(f'will not overwrite {target}')
            target.write_text(''.join(json.dumps(x, ensure_ascii=False)+'\n' for x in rows), encoding='utf8')
            print(f'wrote {target} ({len(rows)} samples)', flush=True)

if __name__ == '__main__': main()
