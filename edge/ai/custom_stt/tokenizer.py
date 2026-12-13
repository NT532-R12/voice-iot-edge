"""Character vocabulary and greedy CTC collapse."""
import re
import unicodedata
import numpy as np

TOKENS = ['<blank>', ' '] + list('abcdefghijklmnopqrstuvwxyz') + ["'"]
VI_CHARS = list('àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ')
BILINGUAL_TOKENS = TOKENS + VI_CHARS

def normalize(text):
    text = unicodedata.normalize('NFC', text.lower())
    allowed = set(BILINGUAL_TOKENS[1:])
    return re.sub(r'\s+', ' ', ''.join(ch if ch in allowed else ' ' for ch in text)).strip()

def encode(text, tokens=TOKENS):
    table = {c: i for i, c in enumerate(tokens)}
    normalized = normalize(text)
    missing = set(normalized) - set(table)
    if missing:
        raise ValueError(f'Vocabulary does not support characters: {sorted(missing)}')
    return [table[c] for c in normalized]

def decode(ids, tokens=TOKENS):
    out, previous = [], None
    for value in ids:
        idx = int(value)
        if idx != previous and idx != 0:
            if idx >= len(tokens) or idx < 0:
                raise ValueError('Invalid CTC token')
            out.append(tokens[idx])
        previous = idx
    return ''.join(out).strip()

def greedy(logits, tokens=TOKENS):
    logits = np.asarray(logits, dtype=np.float32)
    if logits.ndim != 2 or logits.shape[1] != len(tokens):
        raise ValueError('Invalid logits')
    shifted = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=-1, keepdims=True)
    ids = probs.argmax(axis=-1)
    selected = probs[np.arange(len(ids)), ids]
    nonblank = selected[ids != 0]
    confidence = float(nonblank.mean()) if len(nonblank) else 0.0
    return decode(ids, tokens), confidence
