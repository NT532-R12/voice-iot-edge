"""Compare short-input policies on the same labeled FLEURS validation utterances."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edge.ai.language_id import build_lang_cnn
from scripts.train_lid_large import waveform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts/lid-phase15-kd-t1/best.pt")
    args = parser.parse_args()
    manifest = ROOT / "data/lid-fleurs-large/manifests/val.jsonl"
    rows = [json.loads(s) for s in manifest.read_text(encoding="utf-8").splitlines() if s]
    if not rows or any(row["official_split"] != "dev" for row in rows):
        raise ValueError("Expected official FLEURS dev samples only")
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if checkpoint["frontend"] != "energy_vad_100ms_preroll" or checkpoint["seconds"] != 4:
        raise ValueError("Expected four-second energy-VAD checkpoint")
    labels = list(checkpoint["labels"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_lang_cnn(checkpoint["arch"], len(labels)).to(device).eval()
    model.load_state_dict(checkpoint["state_dict"])
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(rows), 16):
            batch = rows[start:start + 16]
            full = np.stack([waveform(r["audio"], 4) for r in batch])
            short = full[:, :32000]
            for policy, samples in {
                "4s_reference": full,
                "2s_zero_pad": np.pad(short, ((0, 0), (0, 32000))),
                "2s_repeat": np.tile(short, (1, 2)),
                "2s_native": short,
            }.items():
                probs = model(torch.from_numpy(samples).to(device)[:, None]).softmax(-1).cpu().numpy()
                for row, p in zip(batch, probs):
                    predictions.append(dict(policy=policy, audio=row["audio"], expected=row["language"],
                                            predicted=labels[int(p.argmax())], confidence=float(p.max())))
    summary = {}
    for policy in dict.fromkeys(r["policy"] for r in predictions):
        matrix = np.zeros((len(labels), len(labels)), dtype=int)
        for row in predictions:
            if row["policy"] == policy:
                matrix[labels.index(row["expected"]), labels.index(row["predicted"])] += 1
        unk = labels.index("unknown")
        known = [i for i in range(len(labels)) if i != unk]
        summary[policy] = dict(labels=labels, confusion_matrix=matrix.tolist(),
            recall=dict(zip(labels, (matrix.diagonal() / matrix.sum(1)).tolist())),
            macro_f1=float(np.mean(2 * matrix.diagonal() / (matrix.sum(0) + matrix.sum(1)))),
            unknown_far=float(matrix[unk, known].sum() / matrix[unk].sum()),
            known_frr=float(matrix[known, unk].sum() / matrix[known].sum()))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json").write_text(json.dumps(dict(device=str(device),
        checkpoint=str(args.checkpoint), manifest=str(manifest), n=len(rows), results=summary),
        ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.output / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=predictions[0])
        writer.writeheader()
        writer.writerows(predictions)
    for policy, stats in summary.items():
        print(policy, stats)


if __name__ == "__main__":
    main()
