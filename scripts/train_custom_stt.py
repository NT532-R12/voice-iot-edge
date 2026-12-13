"""Train compact character CTC; smoke mode uses generated synthetic signals only."""
from __future__ import annotations
import argparse
import csv
import json
import random
import sys
from pathlib import Path
import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edge.ai.custom_stt.features import log_mel, read_wav
from edge.ai.custom_stt.metrics import error_counts
from edge.ai.custom_stt.model import AcousticModel
from edge.ai.custom_stt.tokenizer import BILINGUAL_TOKENS, TOKENS, encode, greedy

def load_manifest(path):
    with open(path, encoding='utf8') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise ValueError(f'Empty manifest: {path}')
    for row in rows:
        audio = Path(row['audio'])
        if not audio.is_absolute():
            audio = path.parent / audio
        audio = audio.resolve()
        if audio.is_relative_to((ROOT / 'test_audio').resolve()):
            raise ValueError('test_audio must never appear in training manifests')
        row['audio'] = str(audio)
    return rows

class AudioDataset(Dataset):
    def __init__(self, rows, augment=False, smoke=False, tokens=TOKENS):
        self.rows, self.augment, self.smoke, self.tokens = rows, augment, smoke, tokens
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, index):
        row = self.rows[index]
        if self.smoke:
            t = np.arange(8000, dtype=np.float32) / 16000
            audio = (0.25 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)
        else:
            audio = read_wav(Path(row['audio']))
        if self.augment:
            rate = random.uniform(.9, 1.1)
            audio = np.interp(np.arange(0, len(audio), rate), np.arange(len(audio)), audio).astype(np.float32)
            audio *= random.uniform(.7, 1.25)
            rms = np.sqrt(np.mean(audio ** 2) + 1e-12)
            noise = np.random.normal(0, 1, len(audio)).astype(np.float32)
            if random.random() < .5:
                spectrum = np.fft.rfft(noise)
                weights = 1 / np.sqrt(np.maximum(np.fft.rfftfreq(len(noise)), 1 / len(noise)))
                noise = np.fft.irfft(spectrum * weights, n=len(noise)).astype(np.float32)
                noise -= noise.mean()
                noise /= max(float(np.sqrt(np.mean(noise ** 2))), 1e-8)
            audio += noise * (rms / (10 ** (random.uniform(12, 30) / 20)))
        features = log_mel(audio)
        if self.augment:
            for axis, width in ((0, 12), (1, 8)):
                size = random.randint(0, min(width, features.shape[axis] - 1))
                start = random.randint(0, features.shape[axis] - size)
                if axis == 0: features[start:start + size, :] = 0
                else: features[:, start:start + size] = 0
        return torch.from_numpy(features), torch.tensor(encode(row['text'], self.tokens), dtype=torch.long), row['text']

def collate(batch):
    features, labels, texts = zip(*batch)
    lengths = torch.tensor([len(x) for x in features], dtype=torch.long)
    target_lengths = torch.tensor([len(x) for x in labels], dtype=torch.long)
    return nn.utils.rnn.pad_sequence(features, batch_first=True), torch.cat(labels), lengths, target_lengths, texts

def run_epoch(model, loader, device, optimizer=None, scaler=None, tokens=TOKENS):
    train = optimizer is not None
    model.train(train)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    loss_total = words = ref_words = chars = ref_chars = 0
    examples = []
    for features, labels, lengths, target_lengths, texts in loader:
        features = features.to(device)
        if train: optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train), torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
            logits = model(features, lengths)
            out_lengths = model.output_lengths(lengths)
            if (out_lengths < target_lengths).any():
                raise ValueError('Audio too short for CTC transcript')
            # CTC is evaluated in FP32 even when the encoder uses AMP.
            loss = criterion(logits.float().log_softmax(-1).transpose(0, 1), labels, out_lengths, target_lengths)
        if train:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
        loss_total += float(loss.item()) * len(texts)
        for raw, length, target in zip(logits.detach().float().cpu().numpy(), out_lengths, texts):
            prediction, _ = greedy(raw[:int(length)], tokens)
            w, rw, c, rc = error_counts(target, prediction)
            words += w; ref_words += rw; chars += c; ref_chars += rc
            examples.append((target, prediction))
    return loss_total / len(loader.dataset), words / max(1, ref_words), chars / max(1, ref_chars), examples

def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(ROOT / 'configs/stt_custom.yaml'))
    parser.add_argument('--manifests', default=str(ROOT / 'data/stt/manifests'))
    parser.add_argument('--output', default=str(ROOT / 'artifacts/stt'))
    parser.add_argument('--resume')
    parser.add_argument('--smoke-overfit', action='store_true')
    parser.add_argument('--disable-cudnn', action='store_true', help='Work around cuDNN RNN shutdown crashes on affected Windows systems')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--vocab', choices=['en', 'en_vi'], default='en')
    args = parser.parse_args()
    if args.disable_cudnn:
        torch.backends.cudnn.enabled = False
    config = yaml.safe_load(Path(args.config).read_text(encoding='utf8'))
    tokens = BILINGUAL_TOKENS if args.vocab == 'en_vi' else TOKENS
    cfg, model_cfg = config['training'], config['model']
    seed = int(cfg['seed'])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    synthetic_smoke = False
    if args.smoke_overfit:
        train_path = Path(args.manifests) / 'train.jsonl'
        if train_path.exists():
            all_rows = load_manifest(train_path)
            if args.vocab == 'en_vi' and any('language' in row for row in all_rows):
                train_rows = [row for row in all_rows if row.get('language') == 'en'][:16]
                train_rows += [row for row in all_rows if row.get('language') == 'vi'][:16]
                if not train_rows: raise ValueError('No en/vi samples in smoke manifest')
            else:
                train_rows = all_rows[:32]
            print(f'Smoke dataset: {len(train_rows)} training samples (no test_audio)', flush=True)
        else:
            synthetic_smoke = True
            train_rows = [{'text': 'a'}] * 16
            print('Smoke dataset: synthetic single label only; this does not validate speech learning', flush=True)
        val_rows = train_rows
    else:
        folder = Path(args.manifests)
        train_rows = load_manifest(folder / 'train.jsonl')
        val_rows = load_manifest(folder / 'val.jsonl')
        test_rows = load_manifest(folder / 'test.jsonl')
        groups = [{r['text'] for r in x} for x in (train_rows, val_rows, test_rows)]
        if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
            raise ValueError('Transcript overlap across splits')
    batch = int(cfg['batch_size'])
    train_loader = DataLoader(AudioDataset(train_rows, not args.smoke_overfit, synthetic_smoke, tokens), batch_size=batch, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(AudioDataset(val_rows, False, synthetic_smoke, tokens), batch_size=batch, collate_fn=collate)
    model = AcousticModel(vocab_size=len(tokens), **model_cfg).to(device)
    print('Device:', device, 'parameters:', sum(p.numel() for p in model.parameters()), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003 if args.smoke_overfit and not synthetic_smoke else float(cfg['learning_rate']))
    epochs = args.epochs or (250 if args.smoke_overfit else int(cfg['epochs']))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * (3 if args.smoke_overfit and not synthetic_smoke else 1))
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda', init_scale=128.0)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    (out / 'vocab.json').write_text(json.dumps(tokens, ensure_ascii=False), encoding='utf8')
    start, best, best_loss, stale = 0, float('inf'), float('inf'), 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        if ckpt['vocab'] != tokens:
            raise ValueError('Checkpoint vocabulary differs from --vocab')
        model.load_state_dict(ckpt['model']); optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler']); scaler.load_state_dict(ckpt['scaler'])
        start, best, best_loss = ckpt['epoch'] + 1, ckpt['best_wer'], ckpt.get('best_loss', float('inf'))
    log_path = out / ('smoke.csv' if args.smoke_overfit else 'training.csv')
    with log_path.open('a' if args.resume else 'w', newline='', encoding='utf8') as f:
        writer = csv.writer(f)
        if not args.resume: writer.writerow(['epoch','train_loss','train_wer','train_cer','val_loss','val_wer','val_cer'])
        for epoch in range(start, epochs):
            tr = run_epoch(model, train_loader, device, optimizer, scaler, tokens)
            val = run_epoch(model, val_loader, device, tokens=tokens)
            scheduler.step()
            writer.writerow([epoch + 1, *tr[:3], *val[:3]]); f.flush()
            print(f'epoch={epoch + 1} train_loss={tr[0]:.4f} val_loss={val[0]:.4f} val_wer={val[1]:.3f} val_cer={val[2]:.3f} example={val[3][0]}', flush=True)
            improved = val[1] < best or (val[1] == best and val[0] < best_loss)
            if improved: best, best_loss, stale = val[1], val[0], 0
            else: stale += 1
            checkpoint = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(), 'epoch': epoch, 'best_wer': best, 'best_loss': best_loss, 'model_config': model_cfg, 'vocab': tokens}
            torch.save(checkpoint, out / ('smoke_last.pt' if args.smoke_overfit else 'last_model.pt'))
            if improved and not args.smoke_overfit: torch.save(checkpoint, out / 'best_model.pt')
            if args.smoke_overfit and all(a == b for a, b in val[3]):
                print('SMOKE PASS: exact decoded match on smoke samples', flush=True)
                return
            if not args.smoke_overfit and stale >= int(cfg['patience']): break
    if args.smoke_overfit:
        raise SystemExit('SMOKE FAILED: exact overfit not achieved')

if __name__ == '__main__':
    main()
