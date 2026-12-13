"""Train the lightweight 1D or 2D (Log-Mel Spectrogram) CNN language classifier (en / ja / vi).

Imports the exact model builder from ``edge.ai.language_id`` so training and inference
architectures always stay in sync.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import shutil
import sys
import wave
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from edge.ai.language_id import LANG_LABELS, TARGET_SAMPLES, build_lang_cnn
from scripts.plot_cnn_metrics import plot_comparison_charts, plot_single_run_charts

LABELS_MAP = {lang: idx for idx, lang in enumerate(LANG_LABELS)}


class LangDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], augment: bool = False) -> None:
        self.augment = augment
        self.data: list[tuple[np.ndarray, int]] = []
        for wav_path, label in samples:
            with wave.open(str(wav_path), "rb") as wf:
                raw = wf.readframes(wf.getnframes())
            count = len(raw) // 2
            arr = np.frombuffer(raw[: count * 2], dtype=np.int16).copy()
            self.data.append((arr, label))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        arr_i16, label = self.data[idx]
        values = arr_i16.astype(np.float32) / 32768.0

        if self.augment:
            if random.random() < 0.65:
                sub_len = random.randint(16000, min(len(values), 56000))
            else:
                sub_len = min(len(values), TARGET_SAMPLES)

            max_offset = max(0, len(values) - sub_len)
            offset = random.randint(0, max_offset) if max_offset > 0 else 0
            clip = values[offset : offset + sub_len]

            clip = clip * random.uniform(0.65, 1.15)
            lead = random.randint(0, min(3200, TARGET_SAMPLES - len(clip))) if len(clip) < TARGET_SAMPLES else 0
            out = np.zeros(TARGET_SAMPLES, dtype=np.float32)
            out[lead : lead + len(clip)] = clip
            if random.random() < 0.4:
                out += np.random.normal(0.0, 0.002, size=TARGET_SAMPLES).astype(np.float32)
            out = np.clip(out, -1.0, 1.0)
        else:
            if len(values) >= TARGET_SAMPLES:
                out = values[:TARGET_SAMPLES].copy()
            else:
                out = np.zeros(TARGET_SAMPLES, dtype=np.float32)
                out[: len(values)] = values

        tensor = torch.from_numpy(out).unsqueeze(0)
        return tensor, torch.tensor(label, dtype=torch.long)


def collect_samples(dataset_dir: Path, max_per_class: int) -> list[tuple[Path, int]]:
    samples: list[tuple[Path, int]] = []
    for lang, label in LABELS_MAP.items():
        lang_dir = dataset_dir / lang
        if not lang_dir.exists():
            raise FileNotFoundError(f"Missing class folder: {lang_dir}")
        wavs = sorted(lang_dir.glob("*.wav"))[:max_per_class]
        if not wavs:
            raise FileNotFoundError(f"No WAV files found in: {lang_dir}")
        samples.extend((p, label) for p in wavs)
    return samples


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 1D or 2D CNN language classifier (en/ja/vi)")
    parser.add_argument("--arch", choices=("1d", "2d"), default="2d", help="1d=raw waveform CNN, 2d=Log-Mel Spectrogram CNN")
    parser.add_argument("--data-dir", type=Path, default=Path("./dataset_wav"), help="Root folder containing en/, ja/, vi/ WAVs")
    parser.add_argument("--out", type=Path, default=Path("./models/language_cnn_model.pt"))
    parser.add_argument(
        "--backend-out",
        type=Path,
        default=None,
        help="Optional second copy path for voice-iot-backend (defaults to ../voice-iot-backend/models/language_cnn_model.pt for 2d)",
    )
    parser.add_argument("--report-dir", type=Path, default=Path("./reports/cnn"), help="Directory to save timestamped metrics and charts")
    parser.add_argument("--max-per-class", type=int, default=1500)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    _set_seed(args.seed)
    samples = collect_samples(args.data_dir, args.max_per_class)
    labels = [lbl for _, lbl in samples]
    train_items, val_items = train_test_split(samples, test_size=0.2, random_state=args.seed, stratify=labels)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Preloading dataset into RAM (train={len(train_items)}, val={len(val_items)})...", flush=True)
    train_ds = LangDataset(train_items, augment=True)
    val_ds = LangDataset(val_items, augment=False)

    model = build_lang_cnn(arch=args.arch, num_classes=len(LANG_LABELS)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Training {args.arch.upper()} CNN ({n_params:,} params) on device={device} for {args.epochs} epochs...", flush=True)

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, pin_memory=pin_mem)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, pin_memory=pin_mem)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    best_acc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_preds: list[int] = []
    best_targets: list[int] = []
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=pin_mem), y.to(device, non_blocking=pin_mem)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
        scheduler.step()

        model.eval()
        preds_all: list[int] = []
        targets_all: list[int] = []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, non_blocking=pin_mem)
                preds = model(x).argmax(dim=-1).cpu().tolist()
                preds_all.extend(preds)
                targets_all.extend(y.tolist())

        correct = sum(p == t for p, t in zip(preds_all, targets_all))
        acc = (correct / len(targets_all)) * 100.0 if targets_all else 0.0
        avg_loss = total_loss / max(1, len(train_loader))
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), "val_acc": round(acc, 2)})
        print(f"Epoch {epoch:02d}/{args.epochs} | train_loss={avg_loss:.4f} | val_acc={acc:.2f}%", flush=True)

        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            best_preds = preds_all
            best_targets = targets_all

    run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{args.out.stem}"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_payload = {"arch": args.arch, "state_dict": best_state, "labels": LANG_LABELS, "best_val_acc": best_acc}
    torch.save(checkpoint_payload, str(args.out))
    print(f"\nSaved best {args.arch.upper()} model (val_acc={best_acc:.2f}%) to {args.out}", flush=True)

    runs_dir = args.out.parent / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_ckpt_path = runs_dir / f"{run_id}.pt"
    shutil.copy2(args.out, run_ckpt_path)
    print(f"Saved timestamped checkpoint to {run_ckpt_path}", flush=True)

    backend_out = args.backend_out
    if backend_out is None and args.arch == "2d":
        backend_out = Path("../voice-iot-backend/models/language_cnn_model.pt")
    if backend_out:
        backend_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.out, backend_out)
        print(f"Copied model to {backend_out}", flush=True)

    cm = confusion_matrix(best_targets, best_preds, labels=list(range(len(LANG_LABELS))))
    report = classification_report(best_targets, best_preds, target_names=list(LANG_LABELS), digits=4)
    print(f"\n--- Validation Classification Report ({args.arch.upper()} Best Checkpoint) ---")
    print(report)
    print("Confusion Matrix (rows=true, cols=pred, order=en,ja,vi):")
    print(cm)

    metrics_payload = {
        "run_id": run_id,
        "arch": args.arch,
        "params": n_params,
        "best_val_acc": round(best_acc, 2),
        "labels": list(LANG_LABELS),
        "confusion_matrix": cm.tolist(),
        "history": history,
    }
    metrics_json = json.dumps(metrics_payload, indent=2)

    metrics_path = args.out.with_suffix(".metrics.json")
    metrics_path.write_text(metrics_json, encoding="utf-8")
    print(f"Saved training metrics to {metrics_path}")

    args.report_dir.mkdir(parents=True, exist_ok=True)
    run_metrics_path = args.report_dir / f"{run_id}_metrics.json"
    run_metrics_path.write_text(metrics_json, encoding="utf-8")

    saved_charts = plot_single_run_charts(metrics_payload, args.report_dir, run_id)

    m1_path = args.out.parent / "language_cnn_1d.metrics.json"
    m2_path = args.out.parent / "language_cnn_model.metrics.json"
    if m1_path.exists() and m2_path.exists():
        m1 = json.loads(m1_path.read_text(encoding="utf-8"))
        m2 = json.loads(m2_path.read_text(encoding="utf-8"))
        saved_charts.extend(plot_comparison_charts(m1, m2, args.report_dir, prefix=f"{run_id}_"))

    print(f"Saved {len(saved_charts)} charts to {args.report_dir} (run_id={run_id}):")
    for p in saved_charts:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
