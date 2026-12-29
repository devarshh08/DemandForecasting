"""Step 6: PatchTST, a transformer that reads sales history in chunks.

Run from the project root (on Colab with a GPU):  python -m src.patchtst
"""
import copy
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from src import config
from src.evaluate import Q_COLS, save_forecast, score_split, training_scales

CONTEXT = 112                                        # days of history the model reads
PATCH, STRIDE = 16, 8                                # 13 overlapping patches
N_PATCHES = (CONTEXT - PATCH) // STRIDE + 1
D_MODEL, HEADS, LAYERS, DROPOUT = 128, 8, 3, 0.1
BATCH, STEPS_PER_EPOCH, MAX_EPOCHS, PATIENCE = 512, 300, 30, 5
LEARNING_RATE = 5e-4
TRAIN_DAYS = 1095                                    # sample windows from the last 3 training years
ORIGINS = {"val": config.TRAIN_END, "cal": config.VAL_END, "test": config.CAL_END}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
QUANTILES = torch.tensor(config.QUANTILES, dtype=torch.float32, device=DEVICE)


class PatchTST(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(PATCH, D_MODEL)                           # patch -> vector
        self.position = nn.Parameter(torch.randn(N_PATCHES, D_MODEL) * 0.02)
        layer = nn.TransformerEncoderLayer(D_MODEL, HEADS, 4 * D_MODEL, DROPOUT,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, LAYERS, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(D_MODEL), nn.Flatten(), nn.Dropout(DROPOUT),
                                  nn.Linear(N_PATCHES * D_MODEL, config.HORIZON * len(QUANTILES)))

    def forward(self, x):                                                # x: (batch, 112)
        # 1. scale each window by its own level, so all products look alike
        mean = x.mean(1, keepdim=True)
        std = x.std(1, keepdim=True) + 0.1                               # never divide by zero
        z = (x - mean) / std
        # 2. cut into patches, embed them, add position
        patches = z.unfold(1, PATCH, STRIDE)                             # (batch, 13, 16)
        tokens = self.embed(patches) + self.position
        # 3. attention between patches, then predict 28 days x 11 quantiles
        out = self.head(self.encoder(tokens)).view(-1, config.HORIZON, len(QUANTILES))
        # 4. undo the scaling: back to units
        return out * std[:, :, None] + mean[:, :, None]


def pinball_loss(y, q_pred):
    diff = y[:, :, None] - q_pred
    return torch.maximum(QUANTILES * diff, (QUANTILES - 1) * diff).mean()


def load_sales():
    """One row per product, one column per day. Returns the table and each product's launch day."""
    df = pd.read_parquet(config.PROCESSED / "subset.parquet")
    wide = df.pivot(index="item_id", columns="d", values="sales").reindex(columns=range(1, config.TEST_END + 1))
    launch = wide.notna().to_numpy().argmax(axis=1)                      # column position of first day on sale
    sales = wide.fillna(0).to_numpy(dtype="float32").copy()
    # Christmas: the store is shut, so use the sales from a week earlier instead
    for c in np.where(sales.sum(axis=0) < 100)[0]:
        if c >= 7:
            sales[:, c] = sales[:, c - 7]
    return df, wide.index, torch.tensor(sales, device=DEVICE), launch


def training_windows(launch):
    """Every (product, start) whose 28 target days end inside the training period."""
    pairs = []
    last = config.TRAIN_END - config.HORIZON                             # last allowed forecast day
    first = max(CONTEXT, config.TRAIN_END - TRAIN_DAYS)
    for item, day in enumerate(launch):
        origins = np.arange(max(first, day + 28), last + 1)              # at least 28 days on sale
        pairs.append(np.stack([np.full(len(origins), item), origins], axis=1))
    return torch.tensor(np.concatenate(pairs), device=DEVICE)


def predict(model, sales, origin):
    """Forecast the 28 days after `origin` for every product, using only days up to it."""
    model.eval()
    with torch.no_grad():
        q = model(sales[:, origin - CONTEXT:origin])
    return q.clamp(min=0).sort(dim=2).values                             # (products, 28, 11)


def train(sales, windows, seed):
    torch.manual_seed(seed)
    model = PatchTST().to(DEVICE)
    optimiser = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser,