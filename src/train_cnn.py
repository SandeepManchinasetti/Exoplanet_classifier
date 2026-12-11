"""Train the lightweight dual-branch 1D CNN on preprocessed Kepler light-curve views."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import src  # noqa: F401  # configures the native runtime before heavy native imports
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset

from src.cnn_model import DualBranchExoplanetCNN, count_parameters
from src.config import MODELS_DIR, PROCESSED_DATA_DIR, RANDOM_SEED, RESULTS_DIR, set_seed
from src.metrics_utils import compute_classification_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("train_cnn")


class LightCurveDataset(Dataset):
    """Memory-friendly PyTorch dataset for global + local light-curve views."""

    def __init__(
        self,
        global_views: np.ndarray,
        local_views: np.ndarray,
        labels: np.ndarray,
        augment: bool = False,
        seed: int = RANDOM_SEED,
    ) -> None:
        self.global_views = torch.from_numpy(global_views).unsqueeze(1).float()
        self.local_views = torch.from_numpy(local_views).unsqueeze(1).float()
        self.labels = torch.from_numpy(labels).float()
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        global_view = self.global_views[idx]
        local_view = self.local_views[idx]
        if self.augment:
            # Time-reversal symmetry preserves transit physics while curbing overfitting
            if self.rng.random() < 0.5:
                global_view = torch.flip(global_view, dims=[-1])
                local_view = torch.flip(local_view, dims=[-1])
            if self.rng.random() < 0.5:
                global_view = global_view + 0.01 * torch.randn_like(global_view)
                local_view = local_view + 0.01 * torch.randn_like(local_view)
        return global_view, local_view, self.labels[idx]


@torch.no_grad()
def predict_cnn(
    model: DualBranchExoplanetCNN,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    """Run inference on CPU and return positive-class probabilities."""
    model.eval()
    probs: list[np.ndarray] = []
    for global_view, local_view, _ in loader:
        logits = model(global_view.to(device), local_view.to(device))
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs, axis=0) if probs else np.empty((0,), dtype=np.float32)


def train_cnn(
    data_dir: Path = PROCESSED_DATA_DIR,
    model_path: Path = MODELS_DIR / "cnn_model.pt",
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1e-3,
    patience: int = 7,
    seed: int = RANDOM_SEED,
) -> dict:
    """Train dual-branch 1D CNN on CPU with weighted BCE loss and val PR-AUC early stopping."""
    set_seed(seed)
    device = torch.device("cpu")
    torch.set_num_threads(min(4, os.cpu_count() or 4))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X_g_train = np.load(data_dir / "X_global_train.npy")
    X_l_train = np.load(data_dir / "X_local_train.npy")
    y_train = np.load(data_dir / "y_train.npy")

    X_g_val = np.load(data_dir / "X_global_val.npy")
    X_l_val = np.load(data_dir / "X_local_val.npy")
    y_val = np.load(data_dir / "y_val.npy")

    X_g_test = np.load(data_dir / "X_global_test.npy")
    X_l_test = np.load(data_dir / "X_local_test.npy")
    y_test = np.load(data_dir / "y_test.npy")

    if len(y_train) == 0 or len(y_val) == 0 or len(y_test) == 0:
        raise RuntimeError("Train/val/test light-curve arrays must all be non-empty.")

    n_neg = int(np.sum(y_train == 0))
    n_pos = int(np.sum(y_train == 1))
    pos_weight_val = n_neg / max(n_pos, 1)

    train_ds = LightCurveDataset(X_g_train, X_l_train, y_train, augment=True, seed=seed)
    val_ds = LightCurveDataset(X_g_val, X_l_val, y_val, augment=False)
    test_ds = LightCurveDataset(X_g_test, X_l_test, y_test, augment=False)

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = DualBranchExoplanetCNN(dropout=0.3).to(device)
    logger.info(
        "CNN initialized on CPU | params=%d | train=%d (pos=%d, neg=%d, pos_weight=%.3f), val=%d, test=%d",
        count_parameters(model),
        len(y_train),
        n_pos,
        n_neg,
        pos_weight_val,
        len(y_val),
        len(y_test),
    )

    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    best_val_pr_auc = -1.0
    best_epoch = 0
    epochs_without_improve = 0
    best_state: dict | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for g_batch, l_batch, y_batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(g_batch.to(device), l_batch.to(device))
            loss = criterion(logits, y_batch.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(y_batch)

        train_loss = running_loss / len(train_ds)
        val_probs = predict_cnn(model, val_loader, device)
        val_pr_auc = float(average_precision_score(y_val, val_probs))
        scheduler.step(val_pr_auc)

        current_lr = optimizer.param_groups[0]["lr"]
        logger.info(
            "Epoch %02d/%02d | train_loss=%.4f | val_pr_auc=%.4f | lr=%.2e",
            epoch,
            epochs,
            train_loss,
            val_pr_auc,
            current_lr,
        )

        if val_pr_auc > best_val_pr_auc + 1e-4:
            best_val_pr_auc = val_pr_auc
            best_epoch = epoch
            epochs_without_improve = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                logger.info("Early stopping triggered at epoch %d (best epoch=%d).", epoch, best_epoch)
                break

    if best_state is None:
        best_state = model.state_dict()
    model.load_state_dict(best_state)

    val_probs = predict_cnn(model, val_loader, device)
    test_probs = predict_cnn(model, test_loader, device)
    val_metrics = compute_classification_metrics(y_val, val_probs)
    test_metrics = compute_classification_metrics(y_test, test_probs)

    checkpoint = {
        "model_state_dict": best_state,
        "best_epoch": best_epoch,
        "best_val_pr_auc": best_val_pr_auc,
        "pos_weight": float(pos_weight_val),
        "seed": seed,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    torch.save(checkpoint, model_path)
    logger.info("Saved CNN checkpoint to %s", model_path)

    meta_path = data_dir / "preprocessed_metadata.csv"
    if meta_path.exists():
        meta_df = pd.read_csv(meta_path)
        test_meta = meta_df[meta_df["split"] == "test"].reset_index(drop=True)
        if len(test_meta) == len(test_probs):
            test_meta["cnn_prob"] = test_probs
            test_meta.to_csv(MODELS_DIR / "cnn_test_predictions.csv", index=False)

    (RESULTS_DIR / "cnn_metrics.json").write_text(
        json.dumps({"best_epoch": best_epoch, "val": val_metrics, "test": test_metrics}, indent=2),
        encoding="utf-8",
    )

    logger.info(
        "CNN Test Metrics -> PR-AUC=%.4f | ROC-AUC=%.4f | P=%.4f | R=%.4f | F1=%.4f | R@90P=%.4f",
        test_metrics["pr_auc"],
        test_metrics["roc_auc"],
        test_metrics["precision"],
        test_metrics["recall"],
        test_metrics["f1"],
        test_metrics["recall_at_90_precision"],
    )
    return test_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train dual-branch 1D CNN on light curves.")
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--output", type=Path, default=MODELS_DIR / "cnn_model.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    train_cnn(
        data_dir=args.data_dir,
        model_path=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
