"""Validation for WAV input accepted by the on-device CNN."""

import wave
from pathlib import Path


def validate_edge_wav(path: Path) -> None:
    try:
        with wave.open(str(path), 'rb') as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getcomptype()) != (1, 2, 16000, 'NONE'):
                raise ValueError('Edge requires an uncompressed 16-bit, 16 kHz mono WAV file.')
            if audio.getnframes() < 1 or len(audio.readframes(1)) != 2:
                raise ValueError('The WAV file contains no audio samples.')
    except (wave.Error, EOFError) as exc:
        raise ValueError('The uploaded file is not a valid WAV file.') from exc
