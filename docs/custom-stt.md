# Experimental English CTC STT

This is an experimental speech recognizer, not a validated production model. The default remains Faster-Whisper. No trained English checkpoint is supplied. Do not use the smoke checkpoints for a demo or claim accuracy or Pi speed before measuring them.

## Runtime

The STT model reads 16 kHz mono PCM16 WAV, computes log-mel with NumPy, and uses ONNX Runtime. Its blank id is 0 and it returns decoded characters, never an intent lookup. The existing rule-based parser interprets the text. The existing language-ID CNN still imports PyTorch when its model is present: this standalone STT engine needs only NumPy/ONNX Runtime, but the whole existing hybrid gateway does not.

`STT_BACKEND=faster_whisper` (default) and `mock` retain existing behavior. `custom_onnx` forces English and exposes missing/invalid models as errors. `hybrid_onnx` chooses the English CTC model for an explicit English hint or an English CNN prediction above `CONFIDENCE_THRESHOLD`; otherwise it uses Whisper. In hybrid mode, CTC load failures and rejected/empty output fall back to Whisper. A confident but incorrect CNN decision or CTC output can still be wrong. Token confidence is a heuristic, not calibrated language confidence.

Configure `CUSTOM_STT_MODEL_PATH`, `CUSTOM_STT_VOCAB_PATH`, `CUSTOM_STT_THREADS` and `CUSTOM_STT_MIN_CONFIDENCE` in the environment. Keep WAV uploads at `execute=false` during evaluation. `requirements-pi-onnx.txt` contains only additional STT runtime dependencies; install existing gateway dependencies and PyTorch language ID separately.

## Workstation: small data and training

Use the existing conda environment; verify the torch build supports the GPU. Install `requirements-stt-train.txt` and install FFmpeg separately if needed. On the current workstation, CUDA RNN training with cuDNN enabled exited with Windows code -1073740791 after otherwise completing a smoke run; `--disable-cudnn` avoided that in a small test and still uses CUDA. It may reduce speed; verify on your machine.

TTS uses edge-tts and requires Internet; nothing downloads a public dataset. Generation has a network cost and varies with throttling. 1,500 files can take tens of minutes to several hours; training time depends on audio duration, GPU, and settings and may exceed the deadline. Begin with 200–300 samples. Training and validation accuracy on TTS does not establish real human speech accuracy.

```powershell
conda activate nt532-project
cd C:\Users\phat4\workspaces\NT532\project\voice-iot-edge
python -m pip install -r requirements-stt-train.txt
ffmpeg -version
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python scripts/prepare_custom_stt_data.py --num-utterances 200 --workers 4
python scripts/train_custom_stt.py --smoke-overfit --disable-cudnn
python scripts/train_custom_stt.py --disable-cudnn
python scripts/export_custom_stt.py
python scripts/benchmark_stt_models.py
python scripts/package_custom_stt_eval.py
```

Generation uses unique normalized sentences and disjoint TTS voices across train/validation/test, 80/10/10 by utterance; test holds out the prefix “hey room could you” or suffix “for me right now” from both train and validation. These rules do not represent all unseen human speech. Training uses gain, speed, white/pink noise and time/frequency masking. TTS samples are not real speech. Real WAVs with a same-name UTF-8 `.txt` transcript can be placed under `data/stt/real/` or `dataset_wav/en/`; valid files are added to train only, with content deduplication and val/test transcript collision checks. Samples without a transcript are skipped. No speaker independence can be verified for these real files. The six `test_audio/en_*.wav` files are reserved for regression; never add them to training.

`--smoke-overfit` uses up to 32 existing training samples and requires exact greedy text matches. Without a training manifest it tests only a trivial synthetic single-label signal; success does not validate speech learning. Smoke files are named separately and must not be deployed. When trained, the best checkpoint is selected by validation WER (validation loss breaks ties); `last_model.pt` supports `--resume`. `training.csv` contains loss/WER/CER. Quantization targets MatMul to reduce unsupported ConvInteger risk; FP32 and INT8 still require actual accuracy and latency testing on ARM.

## Deploy separately on the Pi

The following creates a **second** Pi container on port 5001, retaining the original on 5000. Copy the updated source and trained artifacts from PowerShell; authenticate over SSH as prompted:

```powershell
ssh phat1123@172.16.1.248 "mkdir -p ~/voice-iot-edge/artifacts/stt ~/voice-iot-edge/scripts ~/voice-iot-edge/test_audio"
scp -r .\edge phat1123@172.16.1.248:~/voice-iot-edge/
scp .\Dockerfile.onnx .\requirements-pi-onnx.txt phat1123@172.16.1.248:~/voice-iot-edge/
scp .\scripts\benchmark_stt_models.py phat1123@172.16.1.248:~/voice-iot-edge/scripts/
Get-ChildItem .\test_audio\en_*.wav | ForEach-Object { scp $_.FullName phat1123@172.16.1.248:~/voice-iot-edge/test_audio/ }
scp .\artifacts\stt\custom_stt_fp32.onnx .\artifacts\stt\vocab.json .\artifacts\stt\best_model.pt .\artifacts\stt\heldout-eval.zip phat1123@172.16.1.248:~/voice-iot-edge/artifacts/stt/
# If created and tested: copy INT8 separately.
scp .\artifacts\stt\custom_stt_int8.onnx phat1123@172.16.1.248:~/voice-iot-edge/artifacts/stt/
```

If INT8 export failed, omit that file; use the FP32 model. On Pi:

```bash
cd ~/voice-iot-edge
python3 -m zipfile -e artifacts/stt/heldout-eval.zip artifacts/stt/heldout
docker build -f Dockerfile.onnx -t voice-iot-edge-onnx:local .
docker run -d --name voice-iot-edge-onnx -p 5001:5000 \
  -e STT_BACKEND=hybrid_onnx \
  -e CUSTOM_STT_MODEL_PATH=/app/custom-stt/custom_stt_fp32.onnx \
  -e CUSTOM_STT_VOCAB_PATH=/app/custom-stt/vocab.json \
  -v "$PWD/artifacts/stt:/app/artifacts/stt" \
  -v "$PWD/artifacts/stt:/app/custom-stt:ro" \
  -v "$PWD/scripts:/app/scripts:ro" \
  -v "$PWD/test_audio:/app/test_audio:ro" \
  -v voice-iot-model-cache:/app/cache \
  voice-iot-edge-onnx:local
docker logs -f voice-iot-edge-onnx
```

Stop following logs with Ctrl+C (the container keeps running). The image runs as root by default; if you change its user, make the output directory writable by that user. Benchmark each model separately so RSS is not contaminated by previously loaded models:

```bash
for model in whisper torch onnx-fp32 onnx-int8; do
  docker exec voice-iot-edge-onnx python scripts/benchmark_stt_models.py \
    --models "$model" --artifacts /app/artifacts/stt \
    --manifest /app/artifacts/stt/heldout/test.jsonl \
    --output "/app/artifacts/stt/reports-pi/$model"
done
```

If the image pull is unavailable, build or load the base image by a trusted route. Test with an English WAV using `mode=edge` and `execute=false`, then also test Vietnamese/Japanese fallback. Inspect logs and output; default model confidence may need calibration on held-out human data. Updating this separate container does not alter the existing container on port 5000.

## Benchmark

`scripts/benchmark_stt_models.py` writes per-sample and per-subset CSV plus Markdown with load, first, warm mean/median/p95, RTF, file size, process RSS, WER, CER and parser intent agreement. Each model runs in the same process: RSS includes previous loaded libraries/models, so for meaningful isolated RSS run one model per process to separate output directories. Whisper model-file size is marked unknown because its cache is external. The first inference is measured separately from model creation. No source data is downloaded except a Whisper model if it is not cached. Use `--models onnx-fp32 onnx-int8` for ONNX-only Pi comparisons, and run Whisper separately.

The training manifests contain absolute workstation paths. After `package_custom_stt_eval.py`, copy `heldout-eval.zip` to Pi and unpack with `python3 -m zipfile -e`; then pass the unpacked `test.jsonl` to `--manifest`. Transfer `scripts/benchmark_stt_models.py`, the six `test_audio/en_*.wav`, the checkpoint (for PyTorch comparison), and artifacts as required. Do not label measured TTS scores as human-speech accuracy.

ONNX FP32 export checks numerical and decoded parity on random tensors with multiple dynamic shapes. INT8 smoke checks its numerical difference only; WER, latency and operator support must be checked on the target Pi before choosing it.
