"""Generate 100 multilingual Smart Room IoT WAV commands for Grafana k6 load testing.

Outputs 100 mono 16 kHz 16-bit PCM WAV files (34 Vietnamese, 33 English, 33 Japanese)
into ``./test_audio_k6`` along with ``manifest.json``, leaving ``./dataset_wav`` (4,500
FLEURS samples) and ``./test_audio`` (18 baseline samples) untouched.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edge.ai.intent_parser import parse_intent_edge
from scripts.prepare_datasets import (
    _bytes_to_16k_mono_pcm16,
    _pcm_wav_bytes,
    _require_ffmpeg,
)

# 34 Vietnamese commands across 9 intents
VI_SPECS: list[tuple[str, str, str, str]] = [
    ("turn_on_fan", "vi-VN-HoaiMyNeural", "+0%", "Bật quạt giúp tôi"),
    ("turn_on_fan", "vi-VN-NamMinhNeural", "+0%", "Mở quạt phòng lên nhé"),
    ("turn_on_fan", "vi-VN-HoaiMyNeural", "-5%", "Làm ơn bật quạt lên"),
    ("turn_on_fan", "vi-VN-NamMinhNeural", "+5%", "Khởi động quạt ngay đi"),
    ("turn_off_fan", "vi-VN-NamMinhNeural", "+0%", "Tắt quạt đi"),
    ("turn_off_fan", "vi-VN-HoaiMyNeural", "+0%", "Làm ơn tắt quạt giúp tôi"),
    ("turn_off_fan", "vi-VN-NamMinhNeural", "-5%", "Ngắt quạt phòng lại nhé"),
    ("turn_off_fan", "vi-VN-HoaiMyNeural", "+5%", "Dừng quạt lại ngay"),
    ("turn_on_led", "vi-VN-HoaiMyNeural", "+0%", "Bật đèn phòng lên"),
    ("turn_on_led", "vi-VN-NamMinhNeural", "+0%", "Mở đèn lên giúp tôi"),
    ("turn_on_led", "vi-VN-HoaiMyNeural", "-5%", "Bật bóng đèn lên nhé"),
    ("turn_on_led", "vi-VN-NamMinhNeural", "+5%", "Mở đèn led trong phòng"),
    ("turn_off_led", "vi-VN-NamMinhNeural", "+0%", "Tắt đèn nhé"),
    ("turn_off_led", "vi-VN-HoaiMyNeural", "+0%", "Tắt đèn phòng giúp tôi"),
    ("turn_off_led", "vi-VN-NamMinhNeural", "-5%", "Ngắt bóng đèn đi"),
    ("turn_off_led", "vi-VN-HoaiMyNeural", "+5%", "Tắt đèn led ngay"),
    ("query_temperature", "vi-VN-HoaiMyNeural", "+0%", "Nhiệt độ phòng hiện tại bao nhiêu"),
    ("query_temperature", "vi-VN-NamMinhNeural", "+0%", "Bây giờ nhiệt độ là bao nhiêu độ"),
    ("query_temperature", "vi-VN-HoaiMyNeural", "-5%", "Kiểm tra nhiệt độ trong phòng"),
    ("query_temperature", "vi-VN-NamMinhNeural", "+5%", "Phòng đang nóng hay lạnh vậy"),
    ("query_humidity", "vi-VN-NamMinhNeural", "+0%", "Độ ẩm hôm nay thế nào"),
    ("query_humidity", "vi-VN-HoaiMyNeural", "+0%", "Độ ẩm hiện tại là bao nhiêu"),
    ("query_humidity", "vi-VN-NamMinhNeural", "-5%", "Kiểm tra độ ẩm trong phòng"),
    ("query_humidity", "vi-VN-HoaiMyNeural", "+5%", "Cho tôi biết độ ẩm phòng"),
    ("query_light", "vi-VN-HoaiMyNeural", "+0%", "Cường độ ánh sáng hiện tại bao nhiêu"),
    ("query_light", "vi-VN-NamMinhNeural", "+0%", "Độ sáng trong phòng thế nào"),
    ("query_light", "vi-VN-HoaiMyNeural", "-5%", "Kiểm tra ánh sáng phòng giúp tôi"),
    ("query_environment", "vi-VN-NamMinhNeural", "+0%", "Thông số môi trường phòng hiện tại"),
    ("query_environment", "vi-VN-HoaiMyNeural", "+0%", "Tình hình phòng bây giờ ra sao"),
    ("query_environment", "vi-VN-NamMinhNeural", "-5%", "Đọc dữ liệu cảm biến trong phòng"),
    ("query_device_status", "vi-VN-HoaiMyNeural", "+0%", "Trạng thái thiết bị hiện tại thế nào"),
    ("query_device_status", "vi-VN-NamMinhNeural", "+0%", "Kiểm tra tình trạng các thiết bị"),
    ("query_device_status", "vi-VN-HoaiMyNeural", "-5%", "Thiết bị nào đang bật vậy"),
    ("query_device_status", "vi-VN-NamMinhNeural", "+5%", "Cho xem trạng thái thiết bị phòng"),
]

# 33 English commands across 9 intents
EN_SPECS: list[tuple[str, str, str, str]] = [
    ("turn_on_fan", "en-US-JennyNeural", "+0%", "Please turn on the fan"),
    ("turn_on_fan", "en-US-GuyNeural", "+0%", "Switch on the fan now"),
    ("turn_on_fan", "en-US-AriaNeural", "-5%", "Could you start the fan"),
    ("turn_on_fan", "en-US-JennyNeural", "+5%", "Enable the room fan please"),
    ("turn_off_fan", "en-US-GuyNeural", "+0%", "Switch off the fan now"),
    ("turn_off_fan", "en-US-JennyNeural", "+0%", "Please turn off the fan"),
    ("turn_off_fan", "en-US-AriaNeural", "-5%", "Stop the fan right now"),
    ("turn_off_fan", "en-US-GuyNeural", "+5%", "Shut off the bedroom fan"),
    ("turn_on_led", "en-US-JennyNeural", "+0%", "Turn on the light"),
    ("turn_on_led", "en-US-GuyNeural", "+0%", "Switch on the LED light"),
    ("turn_on_led", "en-US-AriaNeural", "-5%", "Please turn on the lamp"),
    ("turn_on_led", "en-US-JennyNeural", "+5%", "Enable the room lights now"),
    ("turn_off_led", "en-US-GuyNeural", "+0%", "Turn off the LED"),
    ("turn_off_led", "en-US-JennyNeural", "+0%", "Switch off the light please"),
    ("turn_off_led", "en-US-AriaNeural", "-5%", "Turn off the room lamp"),
    ("turn_off_led", "en-US-GuyNeural", "+5%", "Disable the LED light"),
    ("query_temperature", "en-US-JennyNeural", "+0%", "What is the temperature"),
    ("query_temperature", "en-US-GuyNeural", "+0%", "Check the current room temperature"),
    ("query_temperature", "en-US-AriaNeural", "-5%", "How hot is the room right now"),
    ("query_temperature", "en-US-JennyNeural", "+5%", "Tell me the room temperature"),
    ("query_humidity", "en-US-GuyNeural", "+0%", "What is the current humidity"),
    ("query_humidity", "en-US-JennyNeural", "+0%", "Check the humidity level please"),
    ("query_humidity", "en-US-AriaNeural", "-5%", "How humid is the room today"),
    ("query_light", "en-US-JennyNeural", "+0%", "What is the light level"),
    ("query_light", "en-US-GuyNeural", "+0%", "Check the room brightness please"),
    ("query_light", "en-US-AriaNeural", "-5%", "How many lux is the light level"),
    ("query_environment", "en-US-GuyNeural", "+0%", "Check the room environment condition"),
    ("query_environment", "en-US-JennyNeural", "+0%", "Read all sensor values in the room"),
    ("query_environment", "en-US-AriaNeural", "-5%", "Tell me the current room condition"),
    ("query_device_status", "en-US-GuyNeural", "+0%", "What is the device status"),
    ("query_device_status", "en-US-JennyNeural", "+0%", "Check the status of all devices"),
    ("query_device_status", "en-US-AriaNeural", "-5%", "Tell me what is on right now"),
    ("query_device_status", "en-US-GuyNeural", "+5%", "Show current device status"),
]

# 33 Japanese commands across 9 intents
JA_SPECS: list[tuple[str, str, str, str]] = [
    ("turn_on_fan", "ja-JP-NanamiNeural", "+0%", "扇風機をつけてください"),
    ("turn_on_fan", "ja-JP-KeitaNeural", "+0%", "扇風機をオンにして"),
    ("turn_on_fan", "ja-JP-NanamiNeural", "-5%", "ファンをつけてください"),
    ("turn_on_fan", "ja-JP-KeitaNeural", "+5%", "扇風機を回してください"),
    ("turn_off_fan", "ja-JP-KeitaNeural", "+0%", "扇風機を消して"),
    ("turn_off_fan", "ja-JP-NanamiNeural", "+0%", "扇風機を止めてください"),
    ("turn_off_fan", "ja-JP-KeitaNeural", "-5%", "ファンをオフにしてください"),
    ("turn_off_fan", "ja-JP-NanamiNeural", "+5%", "扇風機を消してください"),
    ("turn_on_led", "ja-JP-NanamiNeural", "+0%", "電気をつけて"),
    ("turn_on_led", "ja-JP-KeitaNeural", "+0%", "照明をつけてください"),
    ("turn_on_led", "ja-JP-NanamiNeural", "-5%", "ライトをオンにしてください"),
    ("turn_on_led", "ja-JP-KeitaNeural", "+5%", "部屋の電気をつけて"),
    ("turn_off_led", "ja-JP-KeitaNeural", "+0%", "照明を消してください"),
    ("turn_off_led", "ja-JP-NanamiNeural", "+0%", "電気を消してください"),
    ("turn_off_led", "ja-JP-KeitaNeural", "-5%", "ライトをオフにして"),
    ("turn_off_led", "ja-JP-NanamiNeural", "+5%", "部屋の電気を消して"),
    ("query_temperature", "ja-JP-NanamiNeural", "+0%", "今の温度を教えて"),
    ("query_temperature", "ja-JP-KeitaNeural", "+0%", "現在の気温はどうですか"),
    ("query_temperature", "ja-JP-NanamiNeural", "-5%", "部屋の温度を教えてください"),
    ("query_temperature", "ja-JP-KeitaNeural", "+5%", "今何度ですか"),
    ("query_humidity", "ja-JP-KeitaNeural", "+0%", "湿度はどうですか"),
    ("query_humidity", "ja-JP-NanamiNeural", "+0%", "今の湿度を教えてください"),
    ("query_humidity", "ja-JP-KeitaNeural", "-5%", "部屋の湿度を教えて"),
    ("query_light", "ja-JP-NanamiNeural", "+0%", "部屋の明るさはどうですか"),
    ("query_light", "ja-JP-KeitaNeural", "+0%", "照度を教えてください"),
    ("query_light", "ja-JP-NanamiNeural", "-5%", "今の明るさを教えて"),
    ("query_environment", "ja-JP-KeitaNeural", "+0%", "部屋の状態を教えてください"),
    ("query_environment", "ja-JP-NanamiNeural", "+0%", "センサーの環境を確認して"),
    ("query_environment", "ja-JP-KeitaNeural", "-5%", "今の環境を教えて"),
    ("query_device_status", "ja-JP-NanamiNeural", "+0%", "デバイスの状態を確認して"),
    ("query_device_status", "ja-JP-KeitaNeural", "+0%", "今の機器の状況はどうですか"),
    ("query_device_status", "ja-JP-NanamiNeural", "-5%", "何がついているか教えて"),
    ("query_device_status", "ja-JP-KeitaNeural", "+5%", "機器のステータスを教えて"),
]


def build_all_specs() -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    for lang, specs in (("vi", VI_SPECS), ("en", EN_SPECS), ("ja", JA_SPECS)):
        for idx, (intent, voice, rate, text) in enumerate(specs, start=1):
            parsed = parse_intent_edge(text, language_hint=lang)
            if parsed.intent != intent:
                raise ValueError(f"Intent mismatch for {lang} '{text}': expected {intent}, got {parsed.intent}")
            items.append(
                {
                    "name": f"{lang}_{idx:02d}_{intent}.wav",
                    "language": lang,
                    "intent": intent,
                    "voice": voice,
                    "rate": rate,
                    "text": text,
                }
            )
    assert len(items) == 100, f"Expected 100 items, got {len(items)}"
    return items


async def _synthesize_one(
    item: dict[str, str],
    out_dir: Path,
    ffmpeg_bin: str | None,
    sem: asyncio.Semaphore,
    overwrite: bool,
) -> None:
    out_path = out_dir / item["name"]
    if out_path.exists() and not overwrite:
        return

    import edge_tts

    async with sem:
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                comm = edge_tts.Communicate(item["text"], item["voice"], rate=item["rate"])
                chunks: list[bytes] = []
                async for chunk in comm.stream():
                    if chunk["type"] == "audio":
                        chunks.append(chunk["data"])
                pcm = _bytes_to_16k_mono_pcm16(b"".join(chunks), ffmpeg_bin, trim_silence=True)
                if pcm is None or pcm.size == 0:
                    raise RuntimeError(f"Failed to convert audio for {item['name']}")
                out_path.write_bytes(_pcm_wav_bytes(pcm, 16000))
                return
            except Exception as exc:
                last_exc = exc
                await asyncio.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Failed synthesizing {item['name']} after retries: {last_exc}") from last_exc


async def _run(out_dir: Path, concurrency: int, overwrite: bool) -> list[dict[str, str]]:
    ffmpeg_bin = _require_ffmpeg()
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found on PATH; required to convert edge-tts MP3 output to 16 kHz WAV.")
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = build_all_specs()
    sem = asyncio.Semaphore(concurrency)
    await asyncio.gather(*(_synthesize_one(item, out_dir, ffmpeg_bin, sem, overwrite) for item in specs))
    (out_dir / "manifest.json").write_text(json.dumps(specs, ensure_ascii=False, indent=2), encoding="utf-8")
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 100 multilingual IoT command WAVs for k6.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "test_audio_k6")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    specs = asyncio.run(_run(args.out_dir, args.concurrency, args.overwrite))
    print(f"Generated {len(specs)} WAV files + manifest.json in {args.out_dir}")


if __name__ == "__main__":
    main()
