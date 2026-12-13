"""Download balanced multilingual speech (en/ja/vi) and generate Smart Room command test WAVs.

For ``google/fleurs``, streams ``data/<config>/audio/<split>.tar.gz`` directly via
``tarfile`` (mode ``r|gz``) so RAM stays under ~50 MB (unlike the auto-converted Parquet
files whose 700 MB row groups consume ~4.8 GB RAM in PyArrow) and stops as soon as the
target clip count is reached.

Optionally also generates multilingual Smart Room voice command clips in ``./test_audio``
via ``edge-tts`` + ``ffmpeg`` for testing ``scripts/benchmark_compare.py`` and the backend API.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import shutil
import subprocess
import tarfile
import tempfile
import wave
from pathlib import Path
from typing import Iterable, Optional

import httpx
import numpy as np

FLEURS_CONFIGS = {
    "en": "en_us",
    "ja": "ja_jp",
    "vi": "vi_vn",
}

SMART_ROOM_COMMANDS: list[tuple[str, str, str, str]] = [
    # (filename_stem, language, voice, text)
    ("vi_01_turn_on_fan", "vi", "vi-VN-HoaiMyNeural", "Bật quạt giúp tôi"),
    ("vi_02_turn_off_fan", "vi", "vi-VN-NamMinhNeural", "Tắt quạt đi"),
    ("vi_03_turn_on_led", "vi", "vi-VN-HoaiMyNeural", "Bật đèn phòng lên"),
    ("vi_04_turn_off_led", "vi", "vi-VN-NamMinhNeural", "Tắt đèn nhé"),
    ("vi_05_query_temp", "vi", "vi-VN-HoaiMyNeural", "Nhiệt độ phòng hiện tại bao nhiêu"),
    ("vi_06_query_humidity", "vi", "vi-VN-NamMinhNeural", "Độ ẩm hôm nay thế nào"),
    ("en_01_turn_on_fan", "en", "en-US-JennyNeural", "Please turn on the fan"),
    ("en_02_turn_off_fan", "en", "en-US-GuyNeural", "Switch off the fan now"),
    ("en_03_turn_on_led", "en", "en-US-JennyNeural", "Turn on the light"),
    ("en_04_turn_off_led", "en", "en-US-GuyNeural", "Turn off the LED"),
    ("en_05_query_temp", "en", "en-US-JennyNeural", "What is the temperature"),
    ("en_06_query_status", "en", "en-US-GuyNeural", "What is the device status"),
    ("ja_01_turn_on_fan", "ja", "ja-JP-NanamiNeural", "扇風機をつけてください"),
    ("ja_02_turn_off_fan", "ja", "ja-JP-KeitaNeural", "扇風機を消して"),
    ("ja_03_turn_on_led", "ja", "ja-JP-NanamiNeural", "電気をつけて"),
    ("ja_04_turn_off_led", "ja", "ja-JP-KeitaNeural", "照明を消してください"),
    ("ja_05_query_temp", "ja", "ja-JP-NanamiNeural", "今の温度を教えて"),
    ("ja_06_query_humidity", "ja", "ja-JP-KeitaNeural", "湿度はどうですか"),
]


class _ChunkedReader(io.RawIOBase):
    """Adapts an iterator of byte chunks into a readable binary stream for tarfile."""

    def __init__(self, chunk_iter: Iterable[bytes]) -> None:
        self._iter = iter(chunk_iter)
        self._buf = bytearray()

    def readable(self) -> bool:
        return True

    def readinto(self, b: bytearray | memoryview) -> int:
        mv = memoryview(b)
        while not self._buf:
            try:
                chunk = next(self._iter)
                if chunk:
                    self._buf.extend(chunk)
            except StopIteration:
                return 0
        n = min(len(mv), len(self._buf))
        mv[:n] = self._buf[:n]
        del self._buf[:n]
        return n


def _require_ffmpeg() -> Optional[str]:
    return shutil.which("ffmpeg")


def _trim_silence_pcm16(samples: np.ndarray, threshold_ratio: float = 0.03, pad_samples: int = 1600) -> np.ndarray:
    """Trim leading/trailing silence while keeping a small padding margin."""
    if samples.size == 0:
        return samples
    abs_s = np.abs(samples.astype(np.float32))
    peak = float(abs_s.max())
    if peak < 1e-6:
        return samples
    mask = abs_s >= (peak * threshold_ratio)
    if not np.any(mask):
        return samples
    indices = np.where(mask)[0]
    start = max(0, int(indices[0]) - pad_samples)
    end = min(samples.size, int(indices[-1]) + pad_samples + 1)
    return samples[start:end]


def _normalize_pcm16(samples: np.ndarray, target_peak: float = 0.85) -> np.ndarray:
    """Scale quiet clips cleanly to int16 without clipping."""
    arr = samples.astype(np.float32)
    peak = float(np.abs(arr).max()) if arr.size else 0.0
    if peak > 0:
        arr = arr * (target_peak * 32767.0 / peak)
    return np.clip(arr, -32768, 32767).astype(np.int16)


def _decode_in_memory(raw_bytes: bytes) -> Optional[tuple[np.ndarray, int]]:
    """Decode WAV/FLAC/OGG in memory using soundfile or Python's wave module."""
    try:
        import soundfile as sf

        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=-1)
        return data, int(sr)
    except Exception:
        pass

    try:
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            if ch > 1:
                arr = arr.reshape(-1, ch).mean(axis=1)
            return arr, sr
    except Exception:
        pass
    return None


def _bytes_to_16k_mono_pcm16(
    raw_bytes: bytes,
    ffmpeg_bin: Optional[str],
    trim_silence: bool = True,
) -> Optional[np.ndarray]:
    decoded = _decode_in_memory(raw_bytes)
    if decoded is not None:
        arr, sr = decoded
        if sr == 16000:
            pcm = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
            return _normalize_pcm16(_trim_silence_pcm16(pcm) if trim_silence else pcm)

    if not ffmpeg_bin:
        return None

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_dir = Path(tmpdir)
        in_path = tmp_dir / "input.audio"
        out_path = tmp_dir / "out.wav"
        in_path.write_bytes(raw_bytes)
        subprocess.run(
            [ffmpeg_bin, "-y", "-i", str(in_path), "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", str(out_path)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with wave.open(str(out_path), "rb") as wf:
            frames = wf.readframes(wf.getnframes())
        pcm = np.frombuffer(frames, dtype=np.int16)
        if trim_silence:
            pcm = _trim_silence_pcm16(pcm)
        return _normalize_pcm16(pcm)


def _pcm_wav_bytes(pcm: np.ndarray, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _existing_hashes(lang_dir: Path) -> set[str]:
    hashes: set[str] = set()
    for wav in lang_dir.glob("*.wav"):
        hashes.add(hashlib.md5(wav.read_bytes()).hexdigest())
    return hashes


def _stream_fleurs_tar_gz(
    lang: str,
    config: str,
    lang_dir: Path,
    per_class: int,
    start_idx: int,
    seen_hashes: set[str],
    min_samples: int,
    ffmpeg_bin: Optional[str],
) -> int:
    saved = start_idx
    seen = 0
    # When resuming (e.g., ja already has train clips), fetch test/dev first for zero overlap & smaller download
    splits = ("test", "dev", "train") if start_idx > 0 else ("train", "test", "dev")

    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        for split in splits:
            if saved >= per_class:
                break
            url = f"https://huggingface.co/datasets/google/fleurs/resolve/main/data/{config}/audio/{split}.tar.gz"
            print(f"[{lang}] Streaming {split}.tar.gz (low-RAM mode)...", flush=True)
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                stream = io.BufferedReader(_ChunkedReader(resp.iter_bytes(chunk_size=65536)), buffer_size=65536)
                with tarfile.open(fileobj=stream, mode="r|gz") as tf:
                    for member in tf:
                        if saved >= per_class:
                            break
                        if not member.isfile() or not member.name.lower().endswith((".wav", ".flac", ".mp3", ".ogg")):
                            continue
                        extracted = tf.extractfile(member)
                        if extracted is None:
                            continue
                        raw_bytes = extracted.read()
                        seen += 1
                        pcm = _bytes_to_16k_mono_pcm16(raw_bytes, ffmpeg_bin=ffmpeg_bin, trim_silence=True)
                        if pcm is None or pcm.size < min_samples:
                            continue

                        wav_bytes = _pcm_wav_bytes(pcm, sample_rate=16000)
                        digest = hashlib.md5(wav_bytes).hexdigest()
                        if digest in seen_hashes:
                            continue
                        seen_hashes.add(digest)

                        out_path = lang_dir / f"{lang}_{saved:05d}.wav"
                        out_path.write_bytes(wav_bytes)
                        saved += 1
                        if saved == 1 or saved % 25 == 0 or saved == per_class:
                            print(f"[{lang}] Saved {saved}/{per_class} (inspected {seen})", flush=True)

    return saved


def _decode_hf_audio(
    audio_field: object,
    ffmpeg_bin: Optional[str],
    trim_silence: bool = True,
) -> Optional[np.ndarray]:
    if isinstance(audio_field, dict) and "array" in audio_field and "sampling_rate" in audio_field:
        arr = np.asarray(audio_field["array"], dtype=np.float32)
        sr = int(audio_field["sampling_rate"])
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        if sr == 16000:
            pcm = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
            return _normalize_pcm16(_trim_silence_pcm16(pcm) if trim_silence else pcm)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(np.clip(arr * 32767.0, -32768, 32767).astype(np.int16).tobytes())
        return _bytes_to_16k_mono_pcm16(buf.getvalue(), ffmpeg_bin, trim_silence=trim_silence)

    if isinstance(audio_field, dict):
        raw_bytes = audio_field.get("bytes")
        src_path = audio_field.get("path")
        if not raw_bytes and src_path and Path(src_path).exists():
            raw_bytes = Path(src_path).read_bytes()
        if raw_bytes:
            return _bytes_to_16k_mono_pcm16(raw_bytes, ffmpeg_bin, trim_silence=trim_silence)
    return None


def _iter_hf_samples(dataset_name: str, config: str, splits: Iterable[str]) -> Iterable[dict]:
    from datasets import Audio, load_dataset

    for split in splits:
        print(f"  -> Streaming '{split}' from {dataset_name}/{config}...", flush=True)
        try:
            ds = load_dataset(dataset_name, config, split=split, streaming=True, revision="refs/convert/parquet")
        except Exception:
            ds = load_dataset(dataset_name, config, split=split, streaming=True)
        ds = ds.cast_column("audio", Audio(decode=False))
        for item in ds:
            yield item


def download_lang_dataset(
    out_dir: Path,
    per_class: int,
    source: str,
    hf_dataset: str,
    min_sec: float,
    skip_existing: bool,
) -> None:
    ffmpeg_bin = _require_ffmpeg()
    min_samples = int(min_sec * 16000)

    for lang in ("en", "ja", "vi"):
        lang_dir = out_dir / lang
        lang_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(lang_dir.glob("*.wav"))
        if skip_existing and len(existing) >= per_class:
            print(f"[{lang}] Already has {len(existing)} WAV files; skipping.", flush=True)
            continue

        seen_hashes = _existing_hashes(lang_dir) if skip_existing else set()
        start_idx = len(existing) if skip_existing else 0
        config = FLEURS_CONFIGS[lang] if source == "fleurs" else lang

        if source == "fleurs":
            saved = _stream_fleurs_tar_gz(
                lang=lang,
                config=config,
                lang_dir=lang_dir,
                per_class=per_class,
                start_idx=start_idx,
                seen_hashes=seen_hashes,
                min_samples=min_samples,
                ffmpeg_bin=ffmpeg_bin,
            )
            print(f"[{lang}] Finished with {saved} WAV clips in {lang_dir}", flush=True)
            continue

        saved = start_idx
        seen = 0
        print(f"[{lang}] Streaming from {hf_dataset} ({config}) -> target {per_class} unique clips...", flush=True)
        for sample in _iter_hf_samples(hf_dataset, config, splits=("train", "validation", "test")):
            if saved >= per_class:
                break
            seen += 1
            try:
                pcm = _decode_hf_audio(sample["audio"], ffmpeg_bin=ffmpeg_bin, trim_silence=True)
            except Exception:
                continue
            if pcm is None or pcm.size < min_samples:
                continue

            wav_bytes = _pcm_wav_bytes(pcm, sample_rate=16000)
            digest = hashlib.md5(wav_bytes).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)

            out_path = lang_dir / f"{lang}_{saved:05d}.wav"
            out_path.write_bytes(wav_bytes)
            saved += 1
            if saved == 1 or saved % 25 == 0 or saved == per_class:
                print(f"[{lang}] Saved {saved}/{per_class} (inspected {seen})", flush=True)

        print(f"[{lang}] Finished with {saved} WAV clips in {lang_dir}", flush=True)


async def _synthesize_commands_async(out_dir: Path, ffmpeg_bin: str) -> None:
    import edge_tts

    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for stem, _lang, voice, text in SMART_ROOM_COMMANDS:
            mp3_path = tmp / f"{stem}.mp3"
            wav_path = out_dir / f"{stem}.wav"
            communicate = edge_tts.Communicate(text=text, voice=voice)
            await communicate.save(str(mp3_path))
            subprocess.run(
                [ffmpeg_bin, "-y", "-i", str(mp3_path), "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", str(wav_path)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print(f"[test_audio] Generated {wav_path.name} ({text})", flush=True)


def generate_test_commands(out_dir: Path) -> None:
    ffmpeg_bin = _require_ffmpeg()
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg is required on PATH to generate test WAV files.")
    asyncio.run(_synthesize_commands_async(out_dir, ffmpeg_bin))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare balanced WAV dataset and Smart Room test audio")
    parser.add_argument("--out-dir", type=Path, default=Path("./dataset_wav"))
    parser.add_argument("--per-class", type=int, default=1500, help="WAV clips per language (en/ja/vi)")
    parser.add_argument("--source", choices=("fleurs", "common_voice"), default="fleurs")
    parser.add_argument("--hf-dataset", type=str, default="mozilla-foundation/common_voice_17_0")
    parser.add_argument("--min-sec", type=float, default=1.0, help="Skip clips shorter than this after trimming")
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--test-audio-dir", type=Path, default=Path("./test_audio"))
    parser.add_argument("--skip-dataset", action="store_true", help="Only generate Smart Room command WAVs")
    parser.add_argument("--skip-test-audio", action="store_true", help="Skip generating Smart Room test WAVs")
    args = parser.parse_args()

    if not args.skip_dataset:
        download_lang_dataset(
            out_dir=args.out_dir,
            per_class=args.per_class,
            source=args.source,
            hf_dataset=args.hf_dataset,
            min_sec=args.min_sec,
            skip_existing=args.skip_existing,
        )

    if not args.skip_test_audio:
        generate_test_commands(args.test_audio_dir)


if __name__ == "__main__":
    main()
