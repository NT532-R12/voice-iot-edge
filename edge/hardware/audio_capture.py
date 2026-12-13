"""Microphone capture utility supporting sounddevice and ALSA arecord fallback."""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path


class AudioRecorder:
    """Records 16kHz mono 16-bit PCM WAV clips from the connected microphone."""

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate

    def record_to_wav(self, output_path: Path, duration_sec: float = 4.0) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            import numpy as np
            import sounddevice as sd

            n_frames = int(duration_sec * self.sample_rate)
            recording = sd.rec(
                n_frames,
                samplerate=self.sample_rate,
                channels=1,
                dtype="int16",
            )
            sd.wait()
            pcm = np.asarray(recording, dtype=np.int16).tobytes()
            with wave.open(str(output_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(self.sample_rate)
                wf.writeframes(pcm)
            return output_path
        except ImportError:
            arecord = shutil.which("arecord")
            if arecord is None:
                raise RuntimeError(
                    "Neither 'sounddevice' nor 'arecord' is available to record microphone audio."
                )
            cmd = [
                arecord,
                "-f",
                "S16_LE",
                "-r",
                str(self.sample_rate),
                "-c",
                "1",
                "-d",
                str(max(1, int(round(duration_sec)))),
                str(output_path),
            ]
            subprocess.run(cmd, check=True)
            return output_path
