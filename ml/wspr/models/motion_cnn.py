"""Small temporal CNN over motion windows (n, channels, samples)."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class MotionCNN(nn.Module):
    def __init__(self, in_channels: int, n_classes: int, width: int = 32, dropout: float = 0.3):
        super().__init__()

        def block(cin, cout, k):
            return nn.Sequential(nn.Conv1d(cin, cout, k, padding=k // 2), nn.BatchNorm1d(cout), nn.GELU())

        self.encoder = nn.Sequential(
            block(in_channels, width, 7),
            block(width, width, 5), nn.MaxPool1d(2),
            block(width, 2 * width, 5), nn.MaxPool1d(2),
            block(2 * width, 2 * width, 3),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * width, n_classes))

    def forward(self, x):
        return self.head(self.encoder(x))


def standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=(0, 2), keepdims=True)
    sd = X.std(axis=(0, 2), keepdims=True) + 1e-8
    return mu, sd


def train_eval_cnn(Xtr, ytr, Xte, n_classes: int, epochs: int = 60, lr: float = 3e-3,
                   seed: int = 0, augment: bool = True) -> np.ndarray:
    """Trains on (Xtr, ytr) and returns predicted labels for Xte. CPU, deterministic."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mu, sd = standardize_fit(Xtr)
    Xtr = ((Xtr - mu) / sd).astype(np.float32)
    Xte = ((Xte - mu) / sd).astype(np.float32)
    model = MotionCNN(Xtr.shape[1], n_classes)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    lossf = nn.CrossEntropyLoss()
    yt = torch.as_tensor(ytr, dtype=torch.long)
    bs = 32
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(len(Xtr))
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            xb = Xtr[idx]
            if augment:
                shift = rng.integers(-2, 3)
                xb = np.roll(xb, shift, axis=2)
                xb = xb * rng.normal(1, 0.1, size=(len(idx), xb.shape[1], 1)).astype(np.float32)
            if len(idx) < 2:
                continue
            opt.zero_grad()
            loss = lossf(model(torch.from_numpy(xb)), yt[idx])
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(Xte)).argmax(1).numpy()
