# Vendored from https://huggingface.co/laion/neural-audio-fingerprint (model.py) at revision
# 5dd84fa09ddbfb36f0d3740d896fea213cba5d47. Licensed under the Apache License, Version 2.0:
# https://www.apache.org/licenses/LICENSE-2.0 (copy in LICENSES/Apache-2.0.txt). Unmodified
# except for this header; the `load` helper was removed in favour of acrlab.neural.load_laion_fingerprinter.
"""Neural audio fingerprint: 1 s of 16 kHz mono audio (B, 16000) in [-1, 1] -> (B, 128) L2-normalised embedding.

Front end: 64-band log-mel (25 ms window, 10 ms hop, 30 Hz - 8 kHz) divided by the window's mean energy, so the
embedding does not depend on gain. Encoder: patches of 4 frames (25 tokens), a 6-layer pre-LN transformer (width 1024,
16 heads), mean + max pooling and a 2-layer MLP to 128-d.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

SR = WIN = 16000


class LogMel(nn.Module):
    """STFT as a matmul against a Hann-windowed DFT basis, a slaney mel matmul and a gain-invariant log."""

    def __init__(self, n_mels=64, n_fft=512, win=400, hop=160, fmin=30.0, fmax=8000.0, floor=1e-5):
        super().__init__()
        self.n_fft, self.win, self.hop, self.floor, self.nf = n_fft, win, hop, floor, n_fft // 2 + 1
        n = torch.arange(win, dtype=torch.float64)
        w = torch.hann_window(win, periodic=True, dtype=torch.float64)
        off = (n_fft - win) // 2  # the window sits centred inside n_fft, as in torch.stft
        ang = 2 * math.pi * (n[:, None] + off) * torch.arange(self.nf, dtype=torch.float64)[None, :] / n_fft
        basis = torch.cat([w[:, None] * torch.cos(ang), -w[:, None] * torch.sin(ang)], dim=1)  # (win, 2*nf)
        self.register_buffer("basis", basis.float(), persistent=False)
        fb = torchaudio.functional.melscale_fbanks(self.nf, fmin, fmax, n_mels, SR, norm="slaney", mel_scale="slaney")
        self.register_buffer("fb", fb, persistent=False)  # (nf, n_mels)

    def forward(self, x):  # (B, 16000) -> (B, 100, 64)
        pad, off = self.n_fft // 2, (self.n_fft - self.win) // 2
        xp = F.pad(x.float().unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
        fr = xp.unfold(-1, self.n_fft, self.hop)[:, :100, off:off + self.win]
        dt = torch.bfloat16 if torch.is_autocast_enabled() else torch.float32
        X = (fr.to(dt) @ self.basis.to(dt)).float()
        M = (X[..., : self.nf].square() + X[..., self.nf:].square()) @ self.fb
        ref = M.mean(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        return torch.log(M / ref + self.floor) * 0.25


class Block(nn.Module):
    """Pre-LN transformer block with fused QKV and scaled_dot_product_attention."""

    def __init__(self, d, heads, ffn):
        super().__init__()
        self.h = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc1, self.fc2 = nn.Linear(d, ffn * d), nn.Linear(ffn * d, d)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, D))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x)), approximate="tanh"))


class Fingerprinter(nn.Module):
    def __init__(self, d=1024, layers=6, heads=16, ffn=4, dim_out=128):
        super().__init__()
        self.front = LogMel()
        self.patch = nn.Linear(4 * 64, d)
        self.pos = nn.Parameter(torch.zeros(1, 25, d))
        self.enc = nn.Sequential(*[Block(d, heads, ffn) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, dim_out))

    def forward(self, x):
        m = self.front(x)
        z = self.norm(self.enc(self.patch(m.reshape(m.shape[0], 25, 4 * 64)) + self.pos))
        return F.normalize(self.head(torch.cat([z.mean(1), z.amax(1)], dim=-1)).float(), dim=-1)


