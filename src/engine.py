## FILE: src/engine.py
"""Training / evaluation engine: seeding, optimizer, scheduler, AMP loop, checkpointing."""
from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from .metrics import classification_metrics
from .models import AdaptiveEnsembleNet, get_parameter_groups

LOGGER = logging.getLogger(__name__)


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, PyTorch and CUDA (DataLoader workers are seeded in dataset.py)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def get_device() -> torch.device:
    """CUDA if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_optimizer(model: AdaptiveEnsembleNet, opt_cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    """AdamW with separate learning rates for backbones, projection/fusion and head."""
    groups = get_parameter_groups(
        model,
        backbone_lr=float(opt_cfg["backbone_lr"]),
        fusion_lr=float(opt_cfg["fusion_lr"]),
        head_lr=float(opt_cfg["head_lr"]),
        weight_decay=float(opt_cfg["weight_decay"]),
    )
    return torch.optim.AdamW(groups)


def log_parameter_groups(optimizer: torch.optim.Optimizer) -> None:
    """Log trainable parameter groups with their learning rates."""
    for g in optimizer.param_groups:
        n = sum(p.numel() for p in g["params"] if p.requires_grad)
        LOGGER.info("Param group %-18s lr=%.2e wd=%.2e trainable_params=%d", g["name"], g["lr"], g["weight_decay"], n)


def build_scheduler(optimizer: torch.optim.Optimizer, sched_cfg: Dict[str, Any], epochs: int):
    """Linear warmup (per epoch) followed by CosineAnnealingLR."""
    if sched_cfg.get("type", "cosine") != "cosine":
        raise ValueError(f"Unsupported scheduler type: {sched_cfg.get('type')}")
    warmup = int(sched_cfg.get("warmup_epochs", 0))
    if warmup >= epochs:
        raise ValueError(f"warmup_epochs ({warmup}) must be smaller than epochs ({epochs}).")
    cosine = CosineAnnealingLR(optimizer, T_max=epochs - warmup, eta_min=float(sched_cfg.get("min_lr", 1e-7)))
    if warmup == 0:
        return cosine
    warm = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup)
    return SequentialLR(optimizer, schedulers=[warm, cosine], milestones=[warmup])


def train_one_epoch(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler, device: torch.device, use_amp: bool, clip_norm: float, desc: str,
) -> Dict[str, float]:
    """One training epoch with AMP and gradient clipping."""
    model.train()
    loss_sum, correct, n = 0.0, 0, 0
    for images, labels, _ in tqdm(loader, desc=desc, leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, enabled=use_amp):
            logits, _ = model(images)
            loss = criterion(logits.float(), labels)
        scaler.scale(loss).backward()
        if clip_norm and clip_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        scaler.step(optimizer)
        scaler.update()
        loss_sum += loss.item() * images.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        n += images.size(0)
    return {"loss": loss_sum / n, "acc": correct / n}


@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device, use_amp: bool,
    criterion: Optional[nn.Module] = None, desc: str = "eval",
) -> Dict[str, Any]:
    """Run inference; returns probabilities, labels, dataset indices and attention weights (or None)."""
    model.eval()
    probs: List[torch.Tensor] = []
    labels_all: List[torch.Tensor] = []
    idx_all: List[torch.Tensor] = []
    attn_all: List[torch.Tensor] = []
    loss_sum, n = 0.0, 0
    for images, labels, indices in tqdm(loader, desc=desc, leave=False):
        images = images.to(device, non_blocking=True)
        labels_d = labels.to(device, non_blocking=True)
        with torch.amp.autocast(device.type, enabled=use_amp):
            logits, attn = model(images)
        logits = logits.float()
        if criterion is not None:
            loss_sum += criterion(logits, labels_d).item() * images.size(0)
        n += images.size(0)
        probs.append(torch.softmax(logits, dim=1).cpu())
        labels_all.append(labels)
        idx_all.append(indices)
        if attn is not None:
            attn_all.append(attn.float().cpu())
    return {
        "loss": loss_sum / n if criterion is not None else float("nan"),
        "y_prob": torch.cat(probs).numpy().astype(np.float64),
        "y_true": torch.cat(labels_all).numpy(),
        "indices": torch.cat(idx_all).numpy(),
        "attn": torch.cat(attn_all).numpy().astype(np.float64) if attn_all else None,
    }


def save_checkpoint(path: Path, *, model, optimizer, scheduler, scaler, epoch: int, best_f1: float,
                    best_epoch: int, cfg: Dict[str, Any], class_to_idx: Dict[str, int], seed: int,
                    mode: str, history: List[Dict[str, Any]], no_improve: int) -> None:
    """Save everything needed to reproduce / resume an experiment."""
    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict(),
        "epoch": epoch,
        "best_val_macro_f1": best_f1,
        "best_epoch": best_epoch,
        "config": cfg,
        "class_to_idx": class_to_idx,
        "seed": seed,
        "mode": mode,
        "history": history,
        "epochs_without_improvement": no_improve,
        "model_description": model.describe(),
    }, path)


def load_checkpoint(path: Path, device: torch.device) -> Dict[str, Any]:
    """Load a checkpoint written by :func:`save_checkpoint`."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location=device, weights_only=False)


def fit(
    model: AdaptiveEnsembleNet, loaders: Dict[str, DataLoader], optimizer: torch.optim.Optimizer,
    scheduler: Any, criterion: nn.Module, cfg: Dict[str, Any], device: torch.device,
    ckpt_dir: Path, metrics_dir: Path, class_to_idx: Dict[str, int], mode: str,
    resume_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train with validation macro-F1 model selection and early stopping.

    Only the train and validation loaders are used here. The test loader is never touched.
    """
    tcfg = cfg["training"]
    epochs = int(tcfg["epochs"])
    patience = int(tcfg["early_stopping_patience"])
    clip = float(tcfg["gradient_clip_norm"])
    seed = int(tcfg["seed"])
    use_amp = bool(tcfg["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    n_bins = int(cfg["metrics"]["ece_bins"])

    history: List[Dict[str, Any]] = []
    best_f1, best_epoch, no_improve, start_epoch = -1.0, 0, 0, 0
    if resume_path is not None:
        ckpt = load_checkpoint(resume_path, device)
        if ckpt["mode"] != mode:
            raise ValueError(f"Checkpoint mode '{ckpt['mode']}' != requested mode '{mode}'.")
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch, best_f1, best_epoch = ckpt["epoch"], ckpt["best_val_macro_f1"], ckpt["best_epoch"]
        history, no_improve = ckpt["history"], ckpt["epochs_without_improvement"]
        LOGGER.info("Resumed from %s at epoch %d (best val macro-F1 %.4f)", resume_path, start_epoch, best_f1)

    ckpt_kwargs = dict(model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler, cfg=cfg,
                       class_to_idx=class_to_idx, seed=seed, mode=mode)
    for epoch in range(start_epoch + 1, epochs + 1):
        tr = train_one_epoch(model, loaders["train"], criterion, optimizer, scaler, device, use_amp, clip,
                             desc=f"train {epoch}/{epochs}")
        val = predict(model, loaders["val"], device, use_amp, criterion, desc=f"val {epoch}/{epochs}")
        vm = classification_metrics(val["y_true"], val["y_prob"], n_bins)
        row: Dict[str, Any] = {
            "epoch": epoch, "train_loss": tr["loss"], "train_acc": tr["acc"], "val_loss": val["loss"],
            "val_acc": vm["accuracy"], "val_f1_macro": vm["f1_macro"], "val_ece": vm["ece"],
        }
        for g in optimizer.param_groups:
            row[f"lr_{g['name']}"] = g["lr"]
        history.append(row)
        pd.DataFrame(history).to_csv(metrics_dir / "history.csv", index=False)
        scheduler.step()

        improved = vm["f1_macro"] > best_f1
        if improved:
            best_f1, best_epoch, no_improve = vm["f1_macro"], epoch, 0
        else:
            no_improve += 1
        state = dict(epoch=epoch, best_f1=best_f1, best_epoch=best_epoch, history=history, no_improve=no_improve)
        if improved:
            save_checkpoint(ckpt_dir / "best_model.pt", **ckpt_kwargs, **state)
        save_checkpoint(ckpt_dir / "last_model.pt", **ckpt_kwargs, **state)

        LOGGER.info(
            "Epoch %3d/%d | train loss %.4f acc %.4f | val loss %.4f acc %.4f macro-F1 %.4f ECE %.4f | %s%s",
            epoch, epochs, tr["loss"], tr["acc"], val["loss"], vm["accuracy"], vm["f1_macro"], vm["ece"],
            " ".join(f"{g['name']}={g['lr']:.2e}" for g in optimizer.param_groups),
            "  <-- new best" if improved else "",
        )
        if no_improve >= patience:
            LOGGER.info("Early stopping: no val macro-F1 improvement for %d epochs.", patience)
            break
    return {"best_epoch": best_epoch, "best_val_macro_f1": best_f1, "history": history,
            "best_checkpoint": ckpt_dir / "best_model.pt"}

