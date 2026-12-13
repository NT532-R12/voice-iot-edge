"""Compact acoustic model. Input features [batch,time,80]; output [batch,time,classes]."""
import torch
from torch import nn

class AcousticModel(nn.Module):
    def __init__(self, vocab_size=29, n_mels=80, hidden=128, dropout=0.1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_mels, 32, 3, stride=2, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, 3, stride=2, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.gru = nn.GRU(128, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.projection = nn.Linear(hidden * 2, vocab_size)

    @staticmethod
    def output_lengths(lengths):
        return ((lengths + 1) // 2 + 1) // 2

    def forward(self, features, lengths=None):
        x = self.conv(features.transpose(1, 2)).transpose(1, 2)
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(x, self.output_lengths(lengths).cpu(), batch_first=True, enforce_sorted=False)
            packed, _ = self.gru(packed)
            x, _ = nn.utils.rnn.pad_packed_sequence(packed, batch_first=True, total_length=x.shape[1])
        else:
            x, _ = self.gru(x)
        return self.projection(x)
