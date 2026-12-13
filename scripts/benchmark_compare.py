"""Compare Edge vs Server voice inference on a folder of WAV test commands."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edge.config import get_edge_settings
from edge.gateway import SmartRoomGateway


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Edge vs Server voice inference")
    parser.add_argument("--audio-dir", type=Path, required=True, help="Directory of .wav test files")
    parser.add_argument("--out-csv", type=Path, default=Path("./benchmarks/edge_vs_server.csv"))
    args = parser.parse_args()

    wavs = sorted(args.audio_dir.glob("*.wav"))
    if not wavs:
        raise SystemExit(f"No .wav files found in {args.audio_dir}")

    settings = get_edge_settings()
    gateway = SmartRoomGateway(settings)

    rows = []
    for mode in ("edge", "server"):
        for wav in wavs:
            res = gateway.process_voice_file(wav, mode=mode, execute=False)
            rows.append(
                {
                    "file": wav.name,
                    "mode": mode,
                    "language": res["language"],
                    "intent": res["intent"],
                    "valid": res["valid"],
                    "inference_latency_ms": res["inference_latency_ms"],
                    "e2e_latency_ms": res["e2e_latency_ms"],
                    "cpu_percent": res["cpu_percent"],
                    "memory_mb": res["memory_mb"],
                    "network_bytes": res["network_bytes"],
                }
            )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} benchmark results to {args.out_csv}")
    for mode in ("edge", "server"):
        subset = [r for r in rows if r["mode"] == mode]
        avg_inf = sum(r["inference_latency_ms"] for r in subset) / len(subset)
        avg_e2e = sum(r["e2e_latency_ms"] for r in subset) / len(subset)
        avg_mem = sum(r["memory_mb"] for r in subset) / len(subset)
        avg_net = sum(r["network_bytes"] for r in subset) / len(subset)
        print(
            f"[{mode.upper()}] samples={len(subset)} | avg_inf={avg_inf:.1f} ms | "
            f"avg_e2e={avg_e2e:.1f} ms | avg_mem={avg_mem:.1f} MB | avg_net={avg_net:.0f} B"
        )


if __name__ == "__main__":
    main()
