"""Run the three CNNs on a Raspberry Pi via OpenSSH and collect their reports."""
import argparse
import csv
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("original", "cnn-ce", "cnn-kd")
RUN = """set -eu
test "$(uname -m)" = aarch64
cd "$1"
mkdir results
uname -smn > results/host.txt
docker build -t voice-iot-edge:lid-bench - <<'DOCKERFILE'
FROM tienphatng237/voice-iot-edge@sha256:2d067e9a3fe55a695a5ac67762cfe847ab229c569b593ad83e608f9c9fcffb3d
RUN python -m pip install --no-cache-dir --only-binary=:all: scikit-learn==1.5.2
DOCKERFILE
run() {
  docker run --rm --network none --user "$(id -u):$(id -g)" \
    -v "$PWD:/bench" -w /bench -e PYTHONPATH=/app voice-iot-edge:lid-bench python "$@"
}
run scripts/benchmark_lid_models.py --model /app/models/language_cnn_model.pt \
  --manifest iot.jsonl --threads 2 --output results/original
for model in cnn-ce cnn-kd; do
  run scripts/evaluate_lid_large.py --checkpoint "$model.pt" --manifest iot.jsonl \
    --seconds 4 --threshold 0 --output "results/$model"
done
"""


def add_text(archive, name, text):
    data = text.encode("utf-8")
    info = tarfile.TarInfo(name)
    info.size = len(data)
    archive.addfile(info, io.BytesIO(data))


def prepare(bundle):
    clips = sorted((ROOT / "test_audio").glob("*.wav"))
    rows = [{"audio": p.relative_to(ROOT).as_posix(), "language": p.name.split("_")[0]}
            for p in clips if p.name.split("_")[0] in {"en", "vi", "ja"}]
    if not rows:
        raise ValueError("No labeled WAV files in test_audio/")
    with tarfile.open(bundle, "w:gz") as archive:
        for row in rows:
            archive.add(ROOT / row["audio"], arcname=row["audio"])
        for name in ("benchmark_lid_models.py", "evaluate_lid_large.py", "train_lid_large.py"):
            archive.add(ROOT / "scripts" / name, arcname="scripts/" + name)
        for label, checkpoint in [("cnn-ce", "lid-phase15-ce-0.00003"), ("cnn-kd", "lid-phase15-kd-t1")]:
            archive.add(ROOT / "artifacts" / checkpoint / "best.pt", arcname=label + ".pt")
        add_text(archive, "iot.jsonl", "".join(json.dumps(row) + "\n" for row in rows))
        add_text(archive, "run.sh", RUN)
    return rows


def collect(result, rows, output):
    expected = {row["audio"]: row["language"] for row in rows}
    files = {}
    report = ["# Kiểm thử LID trên Raspberry Pi", "",
              "Cùng bộ WAV, 2 CPU threads, mỗi model chạy trong container riêng. "
              "Thời gian mỗi WAV gồm tiền xử lý và inference, bao gồm lần suy luận đầu tiên.", "",
              "| Model | Đúng / Tổng | Accuracy | P95 (ms) |",
              "|---|---:|---:|---:|"]
    with tarfile.open(result, "r:gz") as archive:
        for name in ["host.txt"] + [m + "/" + f for m in MODELS for f in ("summary.json", "details.csv")]:
            files[name] = archive.extractfile("results/" + name).read()
    for model in MODELS:
        details = list(csv.DictReader(io.StringIO(files[model + "/details.csv"].decode("utf-8"))))
        if (len(details) != len(expected) or
                {r.get("audio") or r["file"]: r["expected"] for r in details} != expected):
            raise ValueError(f"Incomplete or mismatched report for {model}")
        stats = json.loads(files[model + "/summary.json"])
        correct = sum(r["expected"] == r["predicted"] for r in details)
        report.append(f"| {model} | {correct}/{len(rows)} | {correct/len(rows):.1%} | {stats['p95_ms']:.2f} |")
    report += ["", "Bộ smoke chỉ có EN, JA và VI. Chưa đo khả năng từ chối ngôn ngữ ngoài phạm vi.",
               "Đối chiếu nhãn từng WAV trong details.csv. F1 của hai script dùng tập lớp khác nhau.", ""]
    output.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        dest = output / name
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(data)
    (output / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(output / "REPORT.md", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="phat1123@phat-raspberrypi.local")
    parser.add_argument("--recover", action="store_true",
                        help="Collect the latest complete Pi run, or measure again if none is complete.")
    args = parser.parse_args()
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    remote = f"lid-bench/runs/{run_id}"
    command = f"set -eu; mkdir -p {remote}; cd {remote}; tar -xzf -; "
    if args.recover:
        command += """
for old in $(ls -1dt ../[0-9]*); do
    test -s "$old/results/host.txt" || continue
    complete=yes
    for file in cnn-ce.pt cnn-kd.pt iot.jsonl run.sh scripts/*.py test_audio/*.wav; do
        cmp -s "$file" "$old/$file" || complete=no
    done
    for model in original cnn-ce cnn-kd; do
        test -s "$old/results/$model/summary.json" && test -s "$old/results/$model/details.csv" || complete=no
    done
    if test "$complete" = yes; then
        echo "Recovering Pi measurements from $old" >&2
        cd "$old"; tar -czf - results; exit
    fi
done
"""
    command += 'sh run.sh "$PWD" >&2; tar -czf - results'
    with tempfile.TemporaryDirectory() as tmp:
        bundle, result = Path(tmp) / "input.tgz", Path(tmp) / "result.tgz"
        rows = prepare(bundle)
        print(f"Pi: ~/{remote} | {len(rows)} WAV | Enter SSH password here if prompted.", flush=True)
        with bundle.open("rb") as src, result.open("wb") as dst:
            subprocess.run(["ssh", "-T", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=12",
                            args.host, command], stdin=src, stdout=dst, check=True)
        collect(result, rows, ROOT / "reports" / "lid-pi" / run_id)


if __name__ == "__main__":
    main()
