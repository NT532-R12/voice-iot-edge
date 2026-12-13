"""Download English or Vietnamese models from pinned revisions with SHA-256 checks."""
import argparse
import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

REV = 'd42f2d9f7ca24806fb667456a18a9f1b60f70d16'
BASE = f'https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/resolve/{REV}'
# Published upstream-file hashes: ipsilondev/sherpa-onnx-streaming-zipformer-en-20M model card.
FILES = {
    'encoder-epoch-99-avg-1.int8.onnx': '3810755ce7c3ab26b42a8bcf39d191308fa27fb0f53358823ba46141d03b7eb3',
    'decoder-epoch-99-avg-1.int8.onnx': '21e2a2acd961b3ac72f55be2f10f1a285e1b0b0ba010d7c0b6eab141411b163c',
    'joiner-epoch-99-avg-1.int8.onnx': 'e085d73b593cf9b0707f370dbd656d58327d3fe36d80d849202ef81df02cb01e',
    'tokens.txt': '49e3c2646595fd907228b3c6787069658f67b17377c60aeb8619c4551b2316fb',
}
VI_REV = 'fe418359e096585707032c023cb4c0b0ff67f43e'
VI_BASE = f'https://huggingface.co/dangvansam/viet-asr/resolve/{VI_REV}/int8'
VI_FILES = {
    'encoder.int8.onnx': '571b7801b887b1ec65630ef3adcf6c3fed610ccdaf4b8c4f8af9d2bbe558331d',
    'decoder.int8.onnx': '7158b5a057fc56a03df5a95ebc5307d5a58bd67c3180b80c4068056104a9d41c',
    'joiner.int8.onnx': '857ed7495ac0d7b109fe881a45ed56e0b54de279adc35c9364bfc721358f599a',
    'tokens.txt': 'bcf511255ff5a63c6572885accac84265203fba0be304b7243cb912c3975d1e4',
}
ALT_REV = '672fbf1b30579d6585301139bb363f42a0ad4a24'
ALT_BASE = f'https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26/resolve/{ALT_REV}'
ALT_FILES = {
    'encoder-epoch-99-avg-1-chunk-16-left-64.int8.onnx': '0d072fd4ef956294ba9db9e9a71a541ac70659095ec4934c8453d8b2fe740187',
    'decoder-epoch-99-avg-1-chunk-16-left-64.int8.onnx': '98da299f471e38bb4e1a8df579b8cc9122d6039576a77e357b3c60f17dd83b02',
    'joiner-epoch-99-avg-1-chunk-16-left-64.int8.onnx': 'd944208d660d67c8d72cd2acaeac971fa5ceb8c80e76c1968148846fedd6e297',
    'tokens.txt': '49e3c2646595fd907228b3c6787069658f67b17377c60aeb8619c4551b2316fb',
}

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['en', 'vi', 'en-alt'], default='en')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if args.output is None:
        args.output = Path('models/sherpa-' + args.model)
    base, files = {'vi': (VI_BASE, VI_FILES), 'en': (BASE, FILES), 'en-alt': (ALT_BASE, ALT_FILES)}[args.model]
    args.output.mkdir(parents=True, exist_ok=True)
    for name, digest in files.items():
        target = args.output / name
        if target.is_file() and sha256(target) == digest:
            print(f'Verified, skipping {name}')
            continue
        if target.exists():
            raise SystemExit(f'{target} exists but fails SHA-256; preserve it and resolve manually')
        print(f'Downloading {name}', flush=True)
        tmp_name = None
        try:
            with tempfile.NamedTemporaryFile(dir=args.output, delete=False) as tmp:
                tmp_name = tmp.name
                with urllib.request.urlopen(f'{base}/{name}', timeout=60) as source:
                    while chunk := source.read(1024 * 1024):
                        tmp.write(chunk)
            if sha256(Path(tmp_name)) != digest:
                raise ValueError(f'SHA-256 mismatch: {name}')
            os.replace(tmp_name, target)
        finally:
            if tmp_name and os.path.exists(tmp_name):
                os.unlink(tmp_name)

if __name__ == '__main__':
    main()
