"""Quick hardware diagnostic script for Raspberry Pi sensors, GPIO actuators, and mic."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edge.config import get_edge_settings
from edge.hardware.actuators import build_actuator_controller
from edge.hardware.audio_capture import AudioRecorder
from edge.hardware.sensors import build_sensor_reader


def main() -> None:
    settings = get_edge_settings()
    print(f"Hardware mode: {settings.hardware_mode} | Sensor: {settings.sensor_type}")

    sensors = build_sensor_reader(settings)
    actuators = build_actuator_controller(settings)

    try:
        print("1) Reading sensors 3 times...")
        for i in range(3):
            print(f"   Sample {i + 1}: {sensors.read()}")
            time.sleep(1.0)

        print("2) Testing Fan & LED toggles...")
        actuators.set_fan(True)
        time.sleep(1.0)
        actuators.set_fan(False)
        actuators.set_led(True)
        time.sleep(1.0)
        actuators.set_led(False)
        print("   Actuator state:", actuators.get_state())

        print("3) Testing 2-second microphone recording...")
        rec = AudioRecorder(settings.audio_sample_rate)
        out = rec.record_to_wav(Path("./recordings/hardware_check.wav"), duration_sec=2.0)
        print(f"   Recorded audio: {out} ({out.stat().st_size} bytes)")
    finally:
        actuators.cleanup()


if __name__ == "__main__":
    main()
