"""Small temporal CNN over motion windows (n, channels, samples), split into an encoder
(window → embedding) and a classifier head (embedding → logits) so enrollment can use
the frozen encoder for prototypes."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class MotionEncoder(nn.Module):
    def __init__(self, in_channels: int, width: int = 32, embed_dim: int = 64):
        super().__init__()

        def block(cin, cout, k):
            return nn.Sequential(nn.Conv1d(cin, cout, k, padding=k // 2), nn.BatchNorm1d(cout), nn.GELU())

        self.net = nn.Sequential(
            block(in_channels, width, 7),
            block(width, width, 5), nn.MaxPool1d(2),
            block(width, 2 * width, 5), nn.MaxPool1d(2),
            block(2 * width, embed_dim, 3),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )
        self.embed_dim = embed_dim

    def forward(self, x):
        return self.net(x)


class MotionCNN(nn.Module):
    def __init__(self, in_channels: int, n_classes: int, width: int = 32, embed_dim: int = 64, dropout: float = 0.3):
        super().__init__()
        self.encoder = MotionEncoder(in_channels, width, embed_dim)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(embed_dim, n_classes))

    def forward(self, x):
        return self.head(self.encoder(x))


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=(0, 2), keepdims=True)
    sd = X.std(axis=(0, 2), keepdims=True) + 1e-8
    return mu, sd


def augment_batch(xb: np.ndarray, rng: np.random.Generator, head_noise_channels: list[int] | None = None) -> np.ndarray:
    """Time shift, small time stretch, per-channel gain jitter, simulated head motion.
    Operates on standardized windows (n, c, s)."""
    n, c, s = xb.shape
    out = np.empty_like(xb)
    grid = np.arange(s, dtype=np.float64)
    for i in range(n):
        stretch = rng.uniform(0.9, 1.1)
        shift = rng.uniform(-0.06, 0.06) * s
        src = (grid - s / 2) * stretch + s / 2 + shift
        for ch in range(c):
            out[i, ch] = np.interp(src, grid, xb[i, ch], left=0.0, right=0.0)
    out *= rng.normal(1, 0.1, size=(n, c, 1))
    if head_noise_channels:
        walk = np.cumsum(rng.normal(0, 0.02, size=(n, 1, s)), axis=2)
        walk -= walk.mean(axis=2, keepdims=True)
        out[:, head_noise_channels] += walk * rng.uniform(0.5, 1.5, size=(n, len(head_noise_channels), 1))
    return out.astype(np.float32)


def train_cnn(Xtr: np.ndarray, ytr: np.ndarray, n_classes: int, epochs: int = 60, lr: float = 3e-3,
              seed: int = 0, augment: bool = True, weights: np.ndarray | None = None,
              head_noise_channels: list[int] | None = None, width: int = 32, embed_dim: int = 64):
    """Trains a MotionCNN on standardized windows; returns (model, mu, sd)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mu, sd = standardize_fit(Xtr)
    Xs = ((Xtr - mu) / sd).astype(np.float32)
    model = MotionCNN(Xs.shape[1], n_classes, width=width, embed_dim=embed_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    lossf = nn.CrossEntropyLoss(reduction="none")
    yt = torch.as_tensor(ytr, dtype=torch.long)
    wt = torch.as_tensor(weights if weights is not None else np.ones(len(ytr)), dtype=torch.float32)
    bs = 32
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(len(Xs))
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            xb = augment_batch(Xs[idx], rng, head_noise_channels) if augment else Xs[idx]
            opt.zero_grad()
            loss = (lossf(model(torch.from_numpy(xb)), yt[idx]) * wt[idx]).sum() / wt[idx].sum()
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model, mu, sd


@torch.no_grad()
def predict_logits(model: MotionCNN, X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    model.eval()
    return model(torch.from_numpy(((X - mu) / sd).astype(np.float32))).numpy()


@torch.no_grad()
def embed(model: MotionCNN, X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    model.eval()
    return model.encoder(torch.from_numpy(((X - mu) / sd).astype(np.float32))).numpy()


def train_eval_cnn(Xtr, ytr, Xte, n_classes: int, epochs: int = 60, lr: float = 3e-3,
                   seed: int = 0, augment: bool = True) -> np.ndarray:
    """Milestone 1 helper: train and return predicted labels for Xte."""
    model, mu, sd = train_cnn(Xtr, ytr, n_classes, epochs=epochs, lr=lr, seed=seed, augment=augment)
    return predict_logits(model, Xte, mu, sd).argmax(1)
