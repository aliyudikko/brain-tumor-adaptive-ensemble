## FILE: train.py
"""Train and evaluate the adaptive attention-guided ensemble and its ablations.

Examples:
    python train.py --data-dir /kaggle/input/DATASET --mode adaptive
    python train.py --mode concat --seed 7
    python train.py --mode adaptive --resume outputs/<exp_id>/checkpoints/last_model.pt
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import yaml

from src.dataset import audit_duplicates, build_datasets_and_loaders, log_dataset_audit, resolve_splits
from src.engine import (build_optimizer, build_scheduler, fit, get_device, load_checkpoint,
                        log_parameter_groups, predict, seed_everything)
from src.gradcam import generate_gradcam_visualizations
from src.metrics import (ATTN_KEYS, attention_by_correctness, attention_statistics, classification_metrics,
                         classification_report_df, compute_confusion_matrix, plot_attention_distribution,
                         plot_attention_per_class, plot_confusion_matrix, plot_roc_curves,
                         plot_training_curves, to_serializable)
from src.models import ALL_MODES, build_model, count_parameters, verify_model_shapes

LOGGER = logging.getLogger("train")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Adaptive attention-guided ensemble for brain tumor MRI.")
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--mode", default="adaptive", choices=ALL_MODES)
    p.add_argument("--data-dir", default=None, help="Dataset root (overrides YAML dataset paths).")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None,
                   help="Backbone LR; fusion/head LRs are rescaled to keep the configured ratios.")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--resume", default=None, help="Path to last_model.pt of an interrupted run.")
    p.add_argument("--skip-gradcam", action="store_true")
    return p.parse_args()


def load_config(path: str, args: argparse.Namespace) -> Dict[str, Any]:
    """Load YAML and apply CLI overrides."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.data_dir:
        cfg["data"].update({"data_dir": args.data_dir, "train_dir": None, "val_dir": None, "test_dir": None})
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.seed is not None:
        cfg["training"]["seed"] = args.seed
    if args.num_workers is not None:
        cfg["training"]["num_workers"] = args.num_workers
    if args.lr is not None:
        o = cfg["optimizer"]
        ratio_f, ratio_h = o["fusion_lr"] / o["backbone_lr"], o["head_lr"] / o["backbone_lr"]
        o["backbone_lr"], o["fusion_lr"], o["head_lr"] = args.lr, args.lr * ratio_f, args.lr * ratio_h
    if args.skip_gradcam:
        cfg["gradcam"]["enabled"] = False
    return cfg


def setup_logging(log_file: Path) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_file, mode="a")],
                        force=True)


def environment_info() -> Dict[str, Any]:
    return {
        "python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
        "cuda": torch.version.cuda, "timm": timm.__version__, "numpy": np.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def build_predictions_df(result: Dict[str, Any], dataset, class_names) -> pd.DataFrame:
    """Per-sample audit table for the test set."""
    y_true, y_prob, idx, attn = result["y_true"], result["y_prob"], result["indices"], result["attn"]
    y_pred = y_prob.argmax(1)
    df = pd.DataFrame({
        "dataset_index": idx,
        "image_path": [dataset.samples[i][0] for i in idx],
        "true_class": [class_names[t] for t in y_true],
        "pred_class": [class_names[p] for p in y_pred],
    })
    for c, name in enumerate(class_names):
        df[f"prob_{name}"] = y_prob[:, c]
    df["confidence"] = y_prob.max(1)
    for i, key in enumerate(ATTN_KEYS):
        df[key] = attn[:, i] if attn is not None else np.nan
    df["correct"] = y_true == y_pred
    return df


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args)
    mode = args.mode
    seed = int(cfg["training"]["seed"])

    # ----- experiment directory (never overwrites previous runs) -----
    if args.resume:
        exp_dir = Path(args.resume).resolve().parent.parent
        exp_id = exp_dir.name
    else:
        exp_id = f"{mode}_seed{seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        exp_dir = Path(cfg["output"]["root_dir"]) / exp_id
        if exp_dir.exists():
            raise FileExistsError(f"Experiment directory already exists: {exp_dir}")
    out = cfg["output"]
    ckpt_dir, metrics_dir = exp_dir / out["checkpoint_dir"], exp_dir / out["metrics_dir"]
    plots_dir, cam_dir = exp_dir / out["plots_dir"], exp_dir / out["gradcam_dir"]
    for d in (ckpt_dir, metrics_dir, plots_dir, cam_dir):
        d.mkdir(parents=True, exist_ok=True)
    setup_logging(exp_dir / "run.log")
    with open(exp_dir / "config_used.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({"mode": mode, "experiment_id": exp_id, **cfg}, f, sort_keys=False)

    seed_everything(seed, bool(cfg["training"]["deterministic"]))
    device = get_device()
    env = environment_info()
    LOGGER.info("Experiment: %s | mode=%s | seed=%d | device=%s", exp_id, mode, seed, device)
    LOGGER.info("Environment: %s", json.dumps(env))
    LOGGER.info("Configuration:\n%s", yaml.safe_dump(cfg, sort_keys=False))

    # ----- data (split first, augment after) -----
    class_names = cfg["data"]["class_names"]
    splits, class_to_idx = resolve_splits(cfg["data"], seed)
    audit = log_dataset_audit(splits, class_names)
    if cfg["data"].get("check_duplicates", True):
        audit["duplicates"] = audit_duplicates(splits)
    datasets, loaders = build_datasets_and_loaders(cfg, splits, seed, pin_memory=device.type == "cuda")

    # ----- model -----
    model = build_model(cfg, mode).to(device)
    LOGGER.info("Model architecture:\n%s", model)
    LOGGER.info("Instantiated backbones: %s", json.dumps(model.describe()))
    verify_model_shapes(model, int(cfg["data"]["image_size"]), int(cfg["data"]["num_classes"]), device)
    params = count_parameters(model)
    LOGGER.info("Parameters: total=%d trainable=%d", params["total"], params["trainable"])
    optimizer = build_optimizer(model, cfg["optimizer"])
    log_parameter_groups(optimizer)
    scheduler = build_scheduler(optimizer, cfg["scheduler"], int(cfg["training"]["epochs"]))
    criterion = nn.CrossEntropyLoss(label_smoothing=float(cfg["training"]["label_smoothing"]))

    # ----- training (train + validation only) -----
    summary = fit(model, loaders, optimizer, scheduler, criterion, cfg, device, ckpt_dir, metrics_dir,
                  class_to_idx, mode, Path(args.resume) if args.resume else None)
    history_df = pd.DataFrame(summary["history"])
    plot_training_curves(history_df, plots_dir / "training_curves.png")

    # ----- final evaluation: best checkpoint (chosen on validation), test set used once -----
    ckpt = load_checkpoint(summary["best_checkpoint"], device)
    model.load_state_dict(ckpt["model_state"])
    use_amp = bool(cfg["training"]["amp"]) and device.type == "cuda"
    n_bins = int(cfg["metrics"]["ece_bins"])
    val_res = predict(model, loaders["val"], device, use_amp, criterion, "val-best")
    test_res = predict(model, loaders["test"], device, use_amp, criterion, "test")
    val_metrics = classification_metrics(val_res["y_true"], val_res["y_prob"], n_bins)
    test_metrics = classification_metrics(test_res["y_true"], test_res["y_prob"], n_bins)
    LOGGER.info("VALIDATION (best ckpt, epoch %d): %s", summary["best_epoch"], json.dumps(to_serializable(val_metrics)))
    LOGGER.info("TEST: %s", json.dumps(to_serializable(test_metrics)))

    y_true, y_prob = test_res["y_true"], test_res["y_prob"]
    y_pred = y_prob.argmax(1)
    pred_df = build_predictions_df(test_res, datasets["test"], class_names)
    pred_df.to_csv(metrics_dir / "test_predictions.csv", index=False)
    classification_report_df(y_true, y_pred, class_names).to_csv(metrics_dir / "classification_report.csv")
    cm = compute_confusion_matrix(y_true, y_pred, len(class_names))
    plot_confusion_matrix(cm, class_names, plots_dir / "confusion_matrix.png")
    plot_roc_curves(y_true, y_prob, class_names, plots_dir / "roc_curve.png")

    attention_summary = None
    if test_res["attn"] is not None:
        overall, per_class_df = attention_statistics(test_res["attn"], y_true, class_names)
        per_class_df.to_csv(metrics_dir / "attention_per_class.csv", index=False)
        plot_attention_distribution(test_res["attn"], plots_dir / "attention_distribution.png")
        plot_attention_per_class(per_class_df, plots_dir / "attention_per_class.png")
        attention_summary = {
            "note": "Learned sample-dependent contribution weights of the fusion mechanism; "
                    "not uncertainty, confidence or clinical reliability.",
            "overall": overall,
            "per_class": per_class_df.to_dict(orient="records"),
            "by_correctness": attention_by_correctness(test_res["attn"], y_true == y_pred),
        }
        LOGGER.info("Attention (overall mean): %s", overall)
        LOGGER.info("Attention per class:\n%s", per_class_df.to_string(index=False))

    with open(metrics_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(to_serializable({
            "experiment_id": exp_id, "mode": mode, "seed": seed, "best_epoch": summary["best_epoch"],
            "best_val_macro_f1": summary["best_val_macro_f1"], "validation": val_metrics, "test": test_metrics,
            "confusion_matrix": cm, "class_names": class_names, "attention": attention_summary,
            "model": {**model.describe(), **params}, "dataset": audit, "environment": env,
        }), f, indent=2)

    if cfg["gradcam"]["enabled"]:
        generate_gradcam_visualizations(
            model, datasets["test"], pred_df, cam_dir, class_names, device, int(cfg["data"]["image_size"]),
            int(cfg["gradcam"]["samples_per_class"]), int(cfg["gradcam"]["num_misclassified"]), seed)
    LOGGER.info("Done. All outputs in %s", exp_dir)


if __name__ == "__main__":
    main()