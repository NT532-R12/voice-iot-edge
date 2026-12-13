"""Validate speaker-disjoint language-ID manifests before any training.

Each JSONL row needs audio, language, source, speaker_id and sentence_id.
Split files are train.jsonl, val.jsonl and test.jsonl; source-local IDs must
represent the same person/sentence consistently across those splits.
"""
import argparse
import hashlib
import json
import sys
import wave
from collections import Counter, defaultdict
from pathlib import Path

LABELS = {'en', 'vi', 'ja', 'unknown'}


def validate(folder):
    owners = {key: {} for key in ('speaker', 'sentence', 'audio')}
    counts = defaultdict(Counter); errors = []
    for split in ('train', 'val', 'test'):
        path = folder / (split + '.jsonl')
        if not path.is_file():
            errors.append(f'{path}: missing'); continue
        for index, line in enumerate(path.read_text(encoding='utf8').splitlines(), 1):
            try:
                row = json.loads(line)
                required = ('audio', 'language', 'source', 'speaker_id', 'sentence_id')
                absent = [key for key in required if row.get(key) is None or str(row[key]).strip() == '']
                if absent: raise ValueError('missing ' + ', '.join(absent))
                lang = row['language']
                if lang not in LABELS: raise ValueError(f'unsupported label {lang}')
                audio = Path(row['audio'])
                if not audio.is_absolute(): audio = path.parent / audio
                with wave.open(str(audio), 'rb') as f:
                    if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000, 1, 2):
                        raise ValueError('expected 16kHz mono PCM16')
                    if f.getnframes() == 0: raise ValueError('empty audio')
                digest = hashlib.sha256(audio.read_bytes()).hexdigest()
                for key, value in [('speaker', (row['source'], str(row['speaker_id']))),
                                   ('sentence', (row['source'], str(row['sentence_id']))), ('audio', digest)]:
                    prev = owners[key].setdefault(value, split)
                    if prev != split: raise ValueError(f'{key} overlap: {prev} vs {split}')
                counts[split][lang] += 1
            except Exception as exc:
                errors.append(f'{path.name}:{index}: {exc}')
    for split in ('train', 'val', 'test'):
        for lang in sorted(LABELS):
            if not counts[split][lang]: errors.append(f'{split}: missing class {lang}')
    return counts, errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    args = p.parse_args()
    counts, errors = validate(args.folder)
    print(json.dumps({'counts': counts, 'error_count': len(errors), 'examples': errors[:15]}, ensure_ascii=False, indent=2))
    if errors: sys.exit(1)
    print('PASS: no cross-split speaker, sentence or audio overlap detected in supplied metadata; provenance still requires review.')


if __name__ == '__main__': main()
