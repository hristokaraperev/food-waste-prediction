"""
PyTorch model definitions and training helpers for waste prediction.

Exports:
    device           — torch.device (cuda if available, else cpu)
    TweedieLoss      — Tweedie deviance loss (p∈(1,2))
    LSTMModel        — LSTM with learned GoodID embedding
    CausalConv1d     — Causal dilated convolution block
    TCNModel         — Two-layer causal TCN with GoodID embedding
    create_sequences — Build per-group sliding-window sequences
    train_nn         — Fit a PyTorch model with early stopping
    predict_nn       — Run inference and return numpy predictions

Training constants (also imported by evaluation.py and train.py):
    SEED, TWEEDIE_P, LOOKBACK, BATCH_SIZE, NN_EPOCHS,
    NN_LEARNING_RATE, GRAD_CLIP_NORM, GOOD_EMBED_DIM
"""

from __future__ import annotations

import logging

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Training constants
# ---------------------------------------------------------------------------

SEED = 42                # global RNG seed (numpy and torch)
TWEEDIE_P = 1.5          # default Tweedie power for loss/metrics
LOOKBACK = 7             # days per input sequence window
BATCH_SIZE = 512         # mini-batch size for the neural models
NN_EPOCHS = 30           # max epochs (early stopping usually ends sooner)
NN_LEARNING_RATE = 1e-3  # Adam learning rate
GRAD_CLIP_NORM = 1.0     # max gradient L2 norm per step
GOOD_EMBED_DIM = 8       # GoodID embedding dimension

# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info("Using device: %s", device)


# =========================================================================
# Loss function
# =========================================================================

class TweedieLoss(nn.Module):
    """Tweedie deviance loss for zero-inflated positive targets.

    p=1.5 sits between Poisson (p=1) and Gamma (p=2), suitable for
    data with a mass at zero and a right-skewed positive tail.
    """

    def __init__(self, p: float = 1.5, eps: float = 1e-6):
        """Args: p: Tweedie power in (1, 2); eps: floor keeping predictions positive."""
        super().__init__()
        self.p = p
        self.eps = eps

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """Mean Tweedie deviance (constant terms dropped) of y_pred against y_true."""
        y_pred = torch.clamp(y_pred, min=self.eps)
        loss = (
            -y_true * torch.pow(y_pred, 1 - self.p) / (1 - self.p)
            + torch.pow(y_pred, 2 - self.p) / (2 - self.p)
        )
        return torch.mean(loss)


# =========================================================================
# Model architectures
# =========================================================================

class LSTMModel(nn.Module):
    """LSTM with learned GoodID embedding, BatchNorm, Dropout, and Softplus output.

    The GoodID embedding gives the model per-good identity — without it the
    LSTM sees only feature vectors and cannot distinguish between different
    goods that happen to share similar feature values on a given day.
    """

    def __init__(
        self,
        input_dim: int,
        num_goods: int,
        hidden_dim: int = 64,
        good_embed_dim: int = GOOD_EMBED_DIM,
    ):
        """Args: input_dim: features per timestep; num_goods: embedding vocabulary size."""
        super().__init__()
        self.good_embed = nn.Embedding(num_goods, good_embed_dim)
        self.lstm = nn.LSTM(input_dim + good_embed_dim, hidden_dim, batch_first=True)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.dropout1 = nn.Dropout(0.2)
        self.fc1 = nn.Linear(hidden_dim, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.fc2 = nn.Linear(32, 1)
        self.softplus = nn.Softplus()

    def forward(self, x: torch.Tensor, good_id_idx: torch.Tensor) -> torch.Tensor:
        """Predict from (B, L, F) scaled sequences and (B,) good indices; returns (B, 1) >= 0."""
        emb = self.good_embed(good_id_idx)                  # (B, E)
        emb = emb.unsqueeze(1).expand(-1, x.size(1), -1)    # (B, L, E)
        x = torch.cat([x, emb], dim=-1)                     # (B, L, F+E)
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.bn1(out)
        out = self.dropout1(out)
        out = torch.relu(self.fc1(out))
        out = self.bn2(out)
        return self.softplus(self.fc2(out))


class CausalConv1d(nn.Module):
    """Causal convolution: left-pads so output depends only on past inputs."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int):
        """Standard Conv1d parameters; padding is derived so output length equals input length."""
        super().__init__()
        self.pad = nn.ConstantPad1d(((kernel_size - 1) * dilation, 0), 0)
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation)
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Left-pad, convolve, BatchNorm, ReLU over (B, C, L); output keeps length L."""
        out = self.pad(x)
        out = self.conv(out)
        out = self.bn(out)
        return torch.relu(out)


class TCNModel(nn.Module):
    """Two-layer causal TCN with GoodID embedding, BatchNorm, Dropout, and MLP head."""

    def __init__(
        self,
        input_dim: int,
        num_goods: int,
        lookback: int = 7,
        good_embed_dim: int = GOOD_EMBED_DIM,
    ):
        """Args: input_dim: features per timestep; num_goods: embedding vocabulary size;
        lookback: window length (fixes the flattened head's input size)."""
        super().__init__()
        self.good_embed = nn.Embedding(num_goods, good_embed_dim)
        self.conv1 = CausalConv1d(input_dim + good_embed_dim, 128, kernel_size=2, dilation=1)
        self.conv2 = CausalConv1d(128, 128, kernel_size=2, dilation=2)
        self.flatten = nn.Flatten()
        self.dropout1 = nn.Dropout(0.2)
        self.fc1 = nn.Linear(128 * lookback, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
        self.softplus = nn.Softplus()

    def forward(self, x: torch.Tensor, good_id_idx: torch.Tensor) -> torch.Tensor:
        """Predict from (B, L, F) scaled sequences and (B,) good indices; returns (B, 1) >= 0."""
        emb = self.good_embed(good_id_idx)                  # (B, E)
        emb = emb.unsqueeze(1).expand(-1, x.size(1), -1)    # (B, L, E)
        x = torch.cat([x, emb], dim=-1)                     # (B, L, F+E)
        x = x.transpose(1, 2)                               # (B, F+E, L)
        x = self.conv2(self.conv1(x))
        x = self.flatten(x)
        x = self.dropout1(x)
        x = torch.relu(self.fc1(x))
        x = self.bn1(x)
        x = torch.relu(self.fc2(x))
        return self.softplus(self.fc3(x))


# =========================================================================
# Sequence construction
# =========================================================================

def create_sequences(
    X: np.ndarray,
    y: np.ndarray,
    group_ids: np.ndarray,
    lookback: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build per-group sliding-window sequences for temporal models.

    Sequences are built INDEPENDENTLY for each group (e.g. each GoodID),
    so no sequence spans group boundaries. Rows for the same group must
    be contiguous and in temporal order (sort by ["GoodID", "date"] first).

    For each group of length n_g, yields (n_g - lookback) sequences.
    Groups with n_g <= lookback produce no sequences.

    Args:
        X: Feature matrix (n_samples, n_features).
        y: Target vector (n_samples,).
        group_ids: Group identifier per row.
        lookback: Number of timesteps per input window.

    Returns:
        X_seq: (n_sequences, lookback, n_features)
        y_seq: (n_sequences,) — target for the step immediately after the window
        seq_group_ids: (n_sequences,) — group id carried by each sequence
        seq_target_positions: (n_sequences,) — original row index of each target
    """
    X_seq: list[np.ndarray] = []
    y_seq: list[float] = []
    seq_group_ids: list = []
    seq_target_positions: list[int] = []

    n = len(X)
    if n == 0:
        empty = np.empty((0, lookback, X.shape[1] if X.ndim > 1 else 0), dtype=X.dtype)
        return (
            empty,
            np.empty((0,), dtype=y.dtype),
            np.empty((0,), dtype=group_ids.dtype),
            np.empty((0,), dtype=np.int64),
        )

    start = 0
    for i in range(1, n + 1):
        at_end = (i == n)
        boundary = at_end or (group_ids[i] != group_ids[start])
        if boundary:
            run_len = i - start
            for j in range(run_len - lookback):
                window_start = start + j
                target_idx = window_start + lookback
                X_seq.append(X[window_start: target_idx])
                y_seq.append(y[target_idx])
                seq_group_ids.append(group_ids[target_idx])
                seq_target_positions.append(target_idx)
            start = i

    if not X_seq:
        empty = np.empty((0, lookback, X.shape[1] if X.ndim > 1 else 0), dtype=X.dtype)
        return (
            empty,
            np.empty((0,), dtype=y.dtype),
            np.empty((0,), dtype=group_ids.dtype),
            np.empty((0,), dtype=np.int64),
        )

    return (
        np.stack(X_seq, axis=0),
        np.asarray(y_seq, dtype=y.dtype),
        np.asarray(seq_group_ids, dtype=group_ids.dtype),
        np.asarray(seq_target_positions, dtype=np.int64),
    )


# =========================================================================
# Training and inference helpers
# =========================================================================

def train_nn(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None = None,
    p: float = TWEEDIE_P,
    epochs: int = NN_EPOCHS,
    patience: int = 5,
) -> list[float]:
    """Train a PyTorch model with Tweedie loss and early stopping.

    Training halts after `patience` epochs without validation improvement.
    NOTE: `best_weights` is a shallow copy of the state dict, so its tensors
    track the live parameters and the final load_state_dict() does NOT roll
    the model back to the best-validation epoch — the model keeps the
    last-trained epoch's weights (at most `patience` epochs past the best).
    The paper's LSTM/TCN results were produced with this behavior; switching
    to a deep copy would change the published numbers.

    Args:
        model: PyTorch model to train.
        train_loader: DataLoader for training data.
        val_loader: Optional DataLoader for validation (enables early stopping).
        p: Tweedie power parameter.
        epochs: Maximum number of training epochs.
        patience: Epochs without val improvement before stopping.

    Returns:
        List of per-epoch average training losses.
    """
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=NN_LEARNING_RATE)
    criterion = TweedieLoss(p=p)

    train_losses = []
    best_val_loss = float("inf")
    best_weights = None
    epochs_no_improve = 0

    for epoch in range(epochs):
        model.train()
        batch_losses = []
        for batch_X, batch_gid, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_gid = batch_gid.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            preds = model(batch_X, batch_gid).squeeze()
            loss = criterion(preds, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)
            optimizer.step()
            batch_losses.append(loss.item())

        avg_train_loss = np.mean(batch_losses)
        train_losses.append(avg_train_loss)

        if val_loader is not None:
            model.eval()
            val_batch_losses = []
            with torch.no_grad():
                for batch_X, batch_gid, batch_y in val_loader:
                    batch_X = batch_X.to(device)
                    batch_gid = batch_gid.to(device)
                    batch_y = batch_y.to(device)
                    preds = model(batch_X, batch_gid).squeeze()
                    loss = criterion(preds, batch_y)
                    val_batch_losses.append(loss.item())

            avg_val_loss = np.mean(val_batch_losses)

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_weights = model.state_dict().copy()
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= patience:
                logger.info(
                    "  Early stopping at epoch %d (Best Val Loss: %.6f)",
                    epoch + 1, best_val_loss,
                )
                break

            if (epoch + 1) % 5 == 0 or epoch == 0:
                logger.info(
                    "  Epoch %d/%d — loss: %.6f | val_loss: %.6f",
                    epoch + 1, epochs, avg_train_loss, avg_val_loss,
                )
        else:
            if (epoch + 1) % 5 == 0 or epoch == 0:
                logger.info(
                    "  Epoch %d/%d — loss: %.6f",
                    epoch + 1, epochs, avg_train_loss,
                )

    if best_weights is not None:
        model.load_state_dict(best_weights)

    return train_losses


def predict_nn(model: nn.Module, loader: DataLoader) -> np.ndarray:
    """Run inference and return predictions as a 1D numpy array."""
    model.eval()
    all_preds = []
    with torch.no_grad():
        for batch_X, batch_gid, _ in loader:
            preds = model(batch_X.to(device), batch_gid.to(device)).squeeze().cpu().numpy()
            if preds.ndim == 0:
                preds = np.array([preds.item()])
            all_preds.extend(preds)
    return np.array(all_preds)
