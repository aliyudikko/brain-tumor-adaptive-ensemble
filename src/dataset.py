## FILE: src/dataset.py
"""Dataset discovery, splitting, auditing, transforms and DataLoader builders.

LEAKAGE POLICY
--------------
* Train / validation / test membership is decided FIRST (from the directory
  layout or a stratified split with a fixed seed).
* Augmentation and preprocessing are applied AFTER splitting, per-sample, inside
  ``Dataset.__getitem__``. Random augmentation is used on the train split only.
* No normalisation statistics are fitted on any data. ImageNet mean/std are the
  fixed statistics of the pretrained backbones.
* The test split is never used for tuning, checkpoint selection or thresholds.
"""

from __future__ import annotations

import hashlib
import logging
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

LOGGER = logging.getLogger(__name__)

REQUIRED_CLASSES: Tuple[str, ...] = ("glioma", "meningioma", "notumor", "pituitary")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SPLIT_ALIASES: Dict[str, Tuple[str, ...]] = {
    "train": ("train", "training"),
    "val": ("val", "valid", "validation"),
    "test": ("test", "testing"),
}

Sample = Tuple[str, int]


# --------------------------------------------------------------------------- #
# Class handling
# --------------------------------------------------------------------------- #
def validate_class_names(class_names: Sequence[str]) -> Dict[str, int]:
    """Verify the configured classes are exactly the required four, in order.

    Classes are never silently renamed or reordered.
    """
    if tuple(class_names) != REQUIRED_CLASSES:
        raise ValueError(
            f"class_names must be exactly {list(REQUIRED_CLASSES)} (in this order); "
            f"got {list(class_names)}."
        )
    return {name: idx for idx, name in enumerate(class_names)}


def _child_dirs(path: Path) -> List[Path]:
    return [p for p in sorted(path.iterdir()) if p.is_dir() and not p.name.startswith(".")]


def _has_class_dirs(path: Path, class_names: Sequence[str]) -> bool:
    return path.is_dir() and all((path / c).is_dir() for c in class_names)


def verify_class_folders(path: Path, class_names: Sequence[str]) -> None:
    """Raise if ``path`` does not contain exactly the expected class folders."""
    if not path.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {path}")
    present = sorted(p.name for p in _child_dirs(path))
    if set(present) != set(class_names):
        raise ValueError(
            f"Directory {path} must contain exactly the class folders "
            f"{sorted(class_names)}; found {present}."
        )


def collect_samples(split_dir: Path, class_to_idx: Dict[str, int]) -> List[Sample]:
    """Collect (path, label) pairs from a directory of class sub-folders."""
    verify_class_folders(split_dir, list(class_to_idx))
    samples: List[Sample] = []
    for cls, idx in class_to_idx.items():
        files = sorted(
            p for p in (split_dir / cls).rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            raise ValueError(f"No images found for class '{cls}' in {split_dir}.")
        samples.extend((str(p), idx) for p in files)
    return samples


# --------------------------------------------------------------------------- #
# Layout discovery and splitting
# --------------------------------------------------------------------------- #
def _find_split_child(root: Path, aliases: Sequence[str], class_names: Sequence[str]) -> Optional[Path]:
    for child in _child_dirs(root):
        if child.name.lower() in aliases and _has_class_dirs(child, class_names):
            return child
    return None


def locate_dataset_root(path: Path, class_names: Sequence[str], max_depth: int = 3) -> Path:
    """Breadth-first search for a directory with class folders or split folders."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {path}")
    queue: List[Tuple[Path, int]] = [(path, 0)]
    while queue:
        current, depth = queue.pop(0)
        if _has_class_dirs(current, class_names):
            return current
        if any(_find_split_child(current, a, class_names) for a in SPLIT_ALIASES.values()):
            return current
        if depth < max_depth:
            queue.extend((c, depth + 1) for c in _child_dirs(current))
    raise FileNotFoundError(
        f"Could not find a dataset layout under {path}. Expected class folders "
        f"{list(class_names)} directly, or inside train/val/test sub-folders."
    )


def stratified_split(samples: List[Sample], held_fraction: float, seed: int) -> Tuple[List[Sample], List[Sample]]:
    """Stratified split of samples -> (remaining, held_out) with a fixed seed."""
    if not 0.0 < held_fraction < 1.0:
        raise ValueError(f"Split fraction must be in (0, 1); got {held_fraction}.")
    labels = [s[1] for s in samples]
    rest, held = train_test_split(samples, test_size=held_fraction, stratify=labels, random_state=seed)
    return sorted(rest), sorted(held)


def resolve_splits(data_cfg: Dict[str, Any], seed: int) -> Tuple[Dict[str, List[Sample]], Dict[str, int]]:
    """Resolve train/val/test sample lists from configuration.

    Supported layouts (in priority order):
      1. Explicit ``train_dir`` (+ ``test_dir``, optional ``val_dir``).
      2. ``data_dir`` containing train/val/test (or Training/Testing) folders.
      3. ``data_dir`` containing only the four class folders (stratified split).
    Existing train/val/test separations are always preserved.
    """
    class_names = data_cfg["class_names"]
    class_to_idx = validate_class_names(class_names)
    val_fraction = float(data_cfg.get("val_fraction", 0.15))
    test_fraction = float(data_cfg.get("test_fraction", 0.15))

    train_path = val_path = test_path = flat_path = None
    if data_cfg.get("train_dir") or data_cfg.get("test_dir"):
        if not (data_cfg.get("train_dir") and data_cfg.get("test_dir")):
            raise ValueError("Explicit mode requires both train_dir and test_dir (val_dir optional).")
        train_path = Path(data_cfg["train_dir"])
        test_path = Path(data_cfg["test_dir"])
        val_path = Path(data_cfg["val_dir"]) if data_cfg.get("val_dir") else None
    elif data_cfg.get("data_dir"):
        root = locate_dataset_root(Path(data_cfg["data_dir"]), class_names)
        LOGGER.info("Dataset root resolved to: %s", root)
        if _has_class_dirs(root, class_names):
            flat_path = root
        else:
            train_path = _find_split_child(root, SPLIT_ALIASES["train"], class_names)
            val_path = _find_split_child(root, SPLIT_ALIASES["val"], class_names)
            test_path = _find_split_child(root, SPLIT_ALIASES["test"], class_names)
            if train_path is None or test_path is None:
                raise ValueError(
                    f"Found split folders under {root} but both a train and a test folder "
                    f"are required (train={train_path}, test={test_path})."
                )
    else:
        raise ValueError("No dataset path given. Set data.data_dir in the YAML or pass --data-dir.")

    splits: Dict[str, List[Sample]] = {}
    if flat_path is not None:
        LOGGER.warning(
            "Only a single directory was found; creating a STRATIFIED train/val/test split "
            "(seed=%d). If the dataset contains near-duplicate images (e.g. slices/augmented "
            "copies of the same scan), this split may leak information between sets. "
            "Prefer a dataset with a predefined, patient-level split.", seed,
        )
        all_samples = collect_samples(flat_path, class_to_idx)
        train_val, test = stratified_split(all_samples, test_fraction, seed)
        train, val = stratified_split(train_val, val_fraction / (1.0 - test_fraction), seed)
        splits = {"train": train, "val": val, "test": test}
    else:
        train = collect_samples(train_path, class_to_idx)
        test = collect_samples(test_path, class_to_idx)
        if val_path is not None:
            val = collect_samples(val_path, class_to_idx)
        else:
            LOGGER.warning(
                "No validation folder found; carving a stratified %.0f%% validation set out of "
                "the TRAIN split (seed=%d). The test split is untouched. Near-duplicate images "
                "inside the training folder may cause optimistic validation scores.",
                val_fraction * 100, seed,
            )
            train, val = stratified_split(train, val_fraction, seed)
        splits = {"train": train, "val": val, "test": test}
    return splits, class_to_idx


# --------------------------------------------------------------------------- #
# Audit
# --------------------------------------------------------------------------- #
def audit_duplicates(splits: Dict[str, List[Sample]]) -> Dict[str, int]:
    """Exact-duplicate audit (MD5 of file bytes) within and across splits."""
    seen: Dict[str, List[str]] = {}
    for split, samples in splits.items():
        for path, _ in samples:
            digest = hashlib.md5(Path(path).read_bytes()).hexdigest()
            seen.setdefault(digest, []).append(split)
    cross = sum(1 for v in seen.values() if len(set(v)) > 1)
    within = sum(1 for v in seen.values() if len(v) > 1 and len(set(v)) == 1)
    if cross:
        LOGGER.warning("DATA LEAKAGE WARNING: %d exact-duplicate images appear in more than one split.", cross)
    if within:
        LOGGER.warning("%d groups of exact-duplicate images exist inside a single split.", within)
    if not cross:
        LOGGER.info("No exact duplicates found across splits.")
    return {"duplicates_across_splits": cross, "duplicate_groups_within_split": within}


def log_dataset_audit(splits: Dict[str, List[Sample]], class_names: Sequence[str]) -> Dict[str, Any]:
    """Log and return the number of images per class and per split."""
    audit: Dict[str, Any] = {"total_images": sum(len(v) for v in splits.values()), "splits": {}}
    LOGGER.info("=== DATASET AUDIT ===")
    LOGGER.info("Total images: %d", audit["total_images"])
    totals: Counter = Counter()
    for split, samples in splits.items():
        counts = Counter(label for _, label in samples)
        totals.update(counts)
        per_class = {class_names[i]: int(counts.get(i, 0)) for i in range(len(class_names))}
        audit["splits"][split] = {"n": len(samples), "per_class": per_class}
        dist = ", ".join(f"{k}={v} ({v / max(len(samples), 1):.1%})" for k, v in per_class.items())
        LOGGER.info("%-5s n=%-6d %s", split, len(samples), dist)
    audit["per_class_total"] = {class_names[i]: int(totals.get(i, 0)) for i in range(len(class_names))}
    LOGGER.info("Images per class (all splits): %s", audit["per_class_total"])
    return audit


# --------------------------------------------------------------------------- #
# Transforms and dataset
# --------------------------------------------------------------------------- #
def build_transforms(image_size: int, aug_cfg: Dict[str, Any], train: bool) -> transforms.Compose:
    """Build train (mild, anatomy-preserving augmentation) or eval (deterministic) transforms."""
    resize = transforms.Resize((image_size, image_size))
    to_tensor = transforms.ToTensor()
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if not train:
        return transforms.Compose([resize, to_tensor, normalize])
    bilinear = transforms.InterpolationMode.BILINEAR
    return transforms.Compose([
        resize,
        transforms.RandomHorizontalFlip(p=float(aug_cfg["hflip_prob"])),
        transforms.RandomRotation(degrees=float(aug_cfg["rotation_degrees"]), interpolation=bilinear),
        transforms.RandomAffine(
            degrees=0,
            translate=(float(aug_cfg["translate"]),) * 2,
            scale=(float(aug_cfg["scale_min"]), float(aug_cfg["scale_max"])),
            interpolation=bilinear,
        ),
        transforms.ColorJitter(brightness=float(aug_cfg["brightness"]), contrast=float(aug_cfg["contrast"])),
        to_tensor,
        normalize,
    ])


class BrainTumorDataset(Dataset):
    """Returns ``(image (3,H,W), label, dataset_index)``."""

    def __init__(self, samples: List[Sample], class_names: Sequence[str], transform: transforms.Compose) -> None:
        self.samples = samples
        self.class_names = list(class_names)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int]:
        path, label = self.samples[idx]
        with Image.open(path) as img:
            image = img.convert("RGB")
        return self.transform(image), label, idx


# --------------------------------------------------------------------------- #
# DataLoaders
# --------------------------------------------------------------------------- #
def seed_worker(worker_id: int) -> None:
    """Seed NumPy and ``random`` inside each DataLoader worker."""
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_datasets_and_loaders(
    cfg: Dict[str, Any],
    splits: Dict[str, List[Sample]],
    seed: int,
    pin_memory: bool,
) -> Tuple[Dict[str, BrainTumorDataset], Dict[str, DataLoader]]:
    """Create datasets and loaders for train/val/test."""
    data_cfg, tr_cfg = cfg["data"], cfg["training"]
    class_names = data_cfg["class_names"]
    image_size = int(data_cfg["image_size"])
    datasets = {
        name: BrainTumorDataset(
            splits[name], class_names, build_transforms(image_size, cfg["augmentation"], train=(name == "train"))
        )
        for name in ("train", "val", "test")
    }
    generator = torch.Generator()
    generator.manual_seed(seed)
    num_workers = int(tr_cfg["num_workers"])
    batch_size = int(tr_cfg["batch_size"])

    sampler = None
    if data_cfg.get("weighted_sampling", False):
        labels = np.array([s[1] for s in splits["train"]])
        counts = np.bincount(labels, minlength=len(class_names)).astype(np.float64)
        weights = 1.0 / counts[labels]
        sampler = WeightedRandomSampler(
            torch.as_tensor(weights, dtype=torch.double), num_samples=len(weights),
            replacement=True, generator=generator,
        )
        LOGGER.info("Using WeightedRandomSampler (inverse class frequency) for training.")

    def make(name: str, shuffle: bool, sampler_: Optional[Any] = None) -> DataLoader:
        return DataLoader(
            datasets[name],
            batch_size=batch_size,
            shuffle=shuffle and sampler_ is None,
            sampler=sampler_,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=seed_worker,
            generator=generator,
            persistent_workers=num_workers > 0,
        )

    loaders = {
        "train": make("train", True, sampler),
        "val": make("val", False),
        "test": make("test", False),
    }
    return datasets, loaders
