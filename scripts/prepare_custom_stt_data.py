"""Generate small disjoint English TTS manifests; no public datasets downloaded."""
from __future__ import annotations
import argparse
import asyncio
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edge.ai.custom_stt.features import read_wav
from edge.ai.custom_stt.tokenizer import normalize

VOICES = {
    'train': ['en-US-AriaNeural', 'en-US-GuyNeural', 'en-GB-SoniaNeural', 'en-AU-NatashaNeural', 'en-IN-PrabhatNeural'],
    'val': ['en-US-JennyNeural', 'en-GB-RyanNeural'],
    'test': ['en-AU-WilliamNeural', 'en-IN-NeerjaNeural'],
}
INTENTS = {
    'turn_on_fan': (['turn on', 'switch on', 'enable', 'start'], ['fan', 'the fan', 'cooling fan', 'living room fan']),
    'turn_off_fan': (['turn off', 'switch off', 'disable', 'stop', 'shut off'], ['fan', 'the fan', 'cooling fan', 'living room fan']),
    'turn_on_led': (['turn on', 'switch on', 'enable', 'start'], ['light', 'lights', 'the led', 'lamp', 'bedroom light']),
    'turn_off_led': (['turn off', 'switch off', 'disable', 'stop', 'shut off'], ['light', 'lights', 'the led', 'lamp', 'bedroom light']),
    'query_temperature': (['check', 'what is', 'tell me', 'give me'], ['temperature', 'the current temperature', 'room temperature']),
    'query_humidity': (['check', 'what is', 'tell me', 'give me'], ['humidity', 'the humidity', 'room humidity']),
    'query_light': (['check', 'what is', 'tell me', 'give me'], ['brightness', 'the light level', 'lux']),
    'query_environment': (['check', 'what is', 'tell me', 'give me'], ['room condition', 'the environment', 'room environment']),
    'query_device_status': (['check', 'what is', 'tell me', 'give me'], ['device status', 'devices status', 'what is on']),
}
PREFIX = ['','please','could you','can you','hey room','hey room please','please can you','could you please','hey room could you']
SUFFIX = ['','please','now','right now','for me','for me please','please now','right now please','for me right now']
NEGATIVE = ['hello there', 'thank you very much', 'good morning', 'i enjoy listening to music', 'what a lovely day', 'this is just a conversation']
NONCOMMANDS = ['tell me a story', 'play some music', 'sing a song', 'read a book', 'open the window', 'describe the weather', 'say hello', 'call my friend']
REGRESSION_TEXT = {
    'please turn on the fan', 'switch off the fan now', 'turn on the light',
    'turn off the led', 'what is the temperature', 'what is the device status',
}

def make_splits(count, seed):
    pool = []
    for intent, (verbs, targets) in INTENTS.items():
        for verb in verbs:
            for target in targets:
                for prefix in PREFIX:
                    for suffix in SUFFIX:
                        text = normalize(' '.join([prefix, verb, target, suffix]))
                        pool.append((text, intent))
    pool.extend((normalize(t), 'unknown') for t in NEGATIVE)
    for phrase in NONCOMMANDS:
        for prefix in PREFIX:
            for suffix in SUFFIX:
                pool.append((normalize(' '.join([prefix, phrase, suffix])), 'unknown'))
    unique = {text: intent for text, intent in pool if text not in REGRESSION_TEXT}
    heldout = [(text, intent) for text, intent in unique.items()
               if text.startswith('hey room could you ') or text.endswith(' for me right now')]
    ordinary = [(text, intent) for text, intent in unique.items()
                if not (text.startswith('hey room could you ') or text.endswith(' for me right now'))]
    rng = random.Random(seed)
    rng.shuffle(heldout); rng.shuffle(ordinary)
    a, b = int(count * .8), int(count * .9)
    if count < 10 or b > len(ordinary) or count - b > len(heldout):
        raise ValueError('Requested count exceeds available disjoint grammar combinations')
    return {'train': ordinary[:a], 'val': ordinary[a:b], 'test': heldout[:count-b]}

async def generate_one(item, voice, wav, semaphore, rate, pitch):
    import edge_tts
    if wav.exists():
        try:
            read_wav(wav)
            return
        except (ValueError, EOFError, OSError):
            pass
    async with semaphore:
        wav.parent.mkdir(parents=True, exist_ok=True)
        mp3 = wav.with_suffix('.mp3')
        tmp = wav.with_suffix('.tmp.wav')
        try:
            await edge_tts.Communicate(item, voice, rate=rate, pitch=pitch).save(str(mp3))
            proc = await asyncio.create_subprocess_exec('ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', str(mp3), '-ar', '16000', '-ac', '1', '-c:a', 'pcm_s16le', str(tmp))
            if await proc.wait() != 0:
                raise RuntimeError(f'ffmpeg failed for {item!r}')
            read_wav(tmp)
            tmp.replace(wav)
        finally:
            mp3.unlink(missing_ok=True)
            tmp.unlink(missing_ok=True)

async def run(args):
    output = Path(args.output).resolve()
    splits = make_splits(args.num_utterances, args.seed)
    reserved = REGRESSION_TEXT | {text for split in ('val', 'test') for text, _ in splits[split]}
    real_items = []
    seen_real = set()
    for root in [Path(args.real_dir), ROOT / 'dataset_wav' / 'en']:
        if not root.exists():
            continue
        for path in root.rglob('*.wav'):
            label = path.with_suffix('.txt')
            if not label.is_file():
                continue
            if path.resolve().is_relative_to((ROOT / 'test_audio').resolve()):
                continue
            text = normalize(label.read_text(encoding='utf8'))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if not text or text in reserved or text.startswith('hey room could you ') or text.endswith(' for me right now') or digest in seen_real:
                continue
            read_wav(path)
            seen_real.add(digest)
            real_items.append({'audio': str(path.resolve()), 'text': text, 'intent': '', 'speaker': path.parent.name, 'source': 'real_sidecar'})
    sem = asyncio.Semaphore(args.workers)
    for split, items in splits.items():
        records = []
        tasks = []
        for i, (text, intent) in enumerate(items):
            speaker = VOICES[split][i % len(VOICES[split])]
            rate = args.rate if args.rate else ['-10%', '+0%', '+10%'][i % 3]
            pitch = args.pitch if args.pitch else ['-5Hz', '+0Hz', '+5Hz'][(i // 3) % 3]
            digest = hashlib.sha256((text + speaker + rate + pitch).encode()).hexdigest()[:20]
            wav = output / 'audio' / split / f'{digest}.wav'
            records.append({'audio': str(wav), 'text': text, 'intent': intent, 'speaker': speaker, 'rate': rate, 'pitch': pitch, 'source': 'synthetic_edge_tts'})
            tasks.append(generate_one(text, speaker, wav, sem, rate, pitch))
        # Small batches avoid scheduling thousands of network requests at once.
        for start in range(0, len(tasks), 50):
            await asyncio.gather(*tasks[start:start + 50])
            print(f'{split}: {min(start + 50, len(tasks))}/{len(tasks)}', flush=True)
        if split == 'train':
            records.extend(real_items)
            if real_items:
                print(f'train: added {len(real_items)} real WAVs with matching .txt transcripts', flush=True)
        folder = output / 'manifests'
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / f'{split}.jsonl.tmp'
        tmp.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in records), encoding='utf-8')
        tmp.replace(folder / f'{split}.jsonl')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', default=str(ROOT / 'data/stt'))
    p.add_argument('--num-utterances', type=int, default=1500)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--rate', default=None, help='Override rate for all samples, e.g. --rate=+5%%')
    p.add_argument('--pitch', default=None, help='Override pitch for all samples, e.g. --pitch=+0Hz')
    p.add_argument('--real-dir', default=str(ROOT / 'data/stt/real'), help='Optional real WAVs with same-name .txt transcripts; train only')
    args = p.parse_args()
    if args.workers < 1:
        p.error('--workers must be positive')
    asyncio.run(run(args))

if __name__ == '__main__':
    main()
