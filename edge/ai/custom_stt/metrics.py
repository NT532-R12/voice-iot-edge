"""Exact token-level edit-distance metrics."""
from .tokenizer import normalize

def distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (x != y)))
        previous = row
    return previous[-1]

def error_counts(reference, hypothesis):
    ref, hyp = normalize(reference), normalize(hypothesis)
    return distance(ref.split(), hyp.split()), len(ref.split()), distance(ref, hyp), len(ref)
