"""Make a portable ZIP of a held-out JSONL manifest and its WAVs."""
import argparse
import json
import zipfile
from pathlib import Path

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', default='data/stt/manifests/test.jsonl')
    p.add_argument('--output', default='artifacts/stt/heldout-eval.zip')
    args = p.parse_args()
    manifest = Path(args.manifest).resolve()
    rows = [json.loads(line) for line in manifest.read_text(encoding='utf8').splitlines() if line.strip()]
    if not rows: raise ValueError('Empty manifest')
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    portable = []
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as z:
        for i, item in enumerate(rows):
            audio = Path(item['audio'])
            if not audio.is_absolute(): audio = manifest.parent / audio
            name = f'audio/{i:05d}.wav'
            z.write(audio, name)
            portable.append({**item, 'audio': name})
        z.writestr('test.jsonl', ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in portable))
    print(f'Wrote {output}: {len(portable)} held-out samples')

if __name__ == '__main__':
    main()
