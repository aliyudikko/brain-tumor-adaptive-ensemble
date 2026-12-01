"""Dataset discovery, leakage-aware splitting, auditing, transforms and DataLoader builders.

LEAKAGE POLICY
--------------
* Train / validation / test membership is decided before augmentation.
* Exact duplicate images (MD5-identical file bytes) are kept within one split.
* The official TEST split is preserved as the evaluation set.
* If an exact duplicate occurs in TEST and TRAIN/VAL, the TEST copy is retained
  and the non-test copy is removed.
* When validation is carved from TRAIN, duplicate groups are split as groups,
  never as individual images.
* Augmentation and preprocessing are applied after splitting, per-sample,
  inside ``Dataset.__getitem__``.
* Random augmentation is used on the train split only.
* No normalisation statistics are fitted on any data. ImageNet mean/std are
  the fixed statistics of the pretrained backbones.
* The test split is never used for tuning, checkpoint selection or thresholds.

NOTE
----
This controls EXACT duplicate leakage. It does not prove patient-level
independence or detect all near-duplicate MRI images.
"""

from __future__ import annotations

import hashlib
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

LOGGER = logging.getLogger(__name__)

REQUIRED_CLASSES: Tuple[str, ...] = (
    "glioma",
    "meningioma",
    "notumor",
    "pituitary",
)

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

SPLIT_ALIASES: Dict[str, Tuple[str, ...]] = {
    "train": ("train", "training"),
    "val": ("val", "valid", "validation"),
    "test": ("test", "testing"),
}

Sample = Tuple[str, int]


# --------------------------------------------------------------------------- #
# Exact duplicate helpers
# --------------------------------------------------------------------------- #

def file_md5(path: str) -> str:
    """Return MD5 digest of the exact file bytes."""
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_duplicate_groups(
    samples: Sequence[Sample],
) -> Dict[str, List[Sample]]:
    """Group samples by exact file-byte MD5 hash."""
    groups: Dict[str, List[Sample]] = defaultdict(list)

    for sample in samples:
        path, label = sample
        groups[file_md5(path)].append(sample)

    return dict(groups)


def validate_duplicate_labels(
    groups: Dict[str, List[Sample]],
) -> None:
    """Raise if identical bytes have conflicting class labels."""
    for digest, group in groups.items():
        labels = {label for _, label in group}

        if len(labels) > 1:
            paths = [path for path, _ in group]

            raise ValueError(
                "Exact duplicate bytes have conflicting labels. "
                f"MD5={digest}, labels={sorted(labels)}, paths={paths[:5]}"
            )


def grouped_stratified_split(
    samples: List[Sample],
    held_fraction: float,
    seed: int,
) -> Tuple[List[Sample], List[Sample]]:
    """Stratified split where exact-duplicate groups remain intact.

    The unit of splitting is an MD5 duplicate group rather than an individual
    image. This prevents identical files from entering different splits.
    """
    if not 0.0 < held_fraction < 1.0:
        raise ValueError(
            f"Split fraction must be in (0, 1); got {held_fraction}."
        )

    groups = build_duplicate_groups(samples)
    validate_duplicate_labels(groups)

    group_items = list(groups.items())

    if len(group_items) < 2:
        raise ValueError(
            "Not enough unique duplicate groups to create a train/held-out split."
        )

    group_digests = [digest for digest, _ in group_items]
    group_labels = [group[0][1] for _, group in group_items]

    group_train, group_held = train_test_split(
        group_digests,
        test_size=held_fraction,
        stratify=group_labels,
        random_state=seed,
    )

    train_hashes = set(group_train)
    held_hashes = set(group_held)

    remaining: List[Sample] = []
    held_out: List[Sample] = []

    for digest, group in groups.items():
        if digest in train_hashes:
            remaining.extend(group)
        elif digest in held_hashes:
            held_out.extend(group)
        else:
            raise RuntimeError(
                f"Internal split error: duplicate group {digest} was not assigned."
            )

    return sorted(remaining), sorted(held_out)


def remove_exact_duplicates_against_reference(
    samples: List[Sample],
    reference_samples: List[Sample],
    sample_name: str,
    reference_name: str,
) -> Tuple[List[Sample], int]:
    """Remove samples whose exact bytes already exist in another split.

    The reference split wins. This is primarily used to protect an official
    test split from having exact copies in train or validation.
    """
    reference_hashes = {
        file_md5(path)
        for path, _ in reference_samples
    }

    kept: List[Sample] = []
    removed = 0

    for sample in samples:
        path, _ = sample

        if file_md5(path) in reference_hashes:
            removed += 1
        else:
            kept.append(sample)

    if removed:
        LOGGER.warning(
            "Removed %d exact-duplicate image(s) from %s because "
            "the identical file bytes already exist in %s.",
            removed,
            sample_name,
            reference_name,
        )

    return sorted(kept), removed


def remove_cross_split_duplicates(
    splits: Dict[str, List[Sample]],
) -> Dict[str, int]:
    """Remove lower-priority copies of exact duplicates.

    Priority:
        test > val > train

    Therefore:
        test copy is retained over train/val;
        val copy is retained over train.

    This function does NOT modify the official test set.
    """
    removed = {
        "train_vs_test": 0,
        "val_vs_test": 0,
        "train_vs_val": 0,
    }

    # TEST has highest priority.
    if "test" in splits:
        splits["train"], removed["train_vs_test"] = (
            remove_exact_duplicates_against_reference(
                splits["train"],
                splits["test"],
                "train",
                "test",
            )
        )

        splits["val"], removed["val_vs_test"] = (
            remove_exact_duplicates_against_reference(
                splits["val"],
                splits["test"],
                "val",
                "test",
            )
        )

    # VALIDATION has priority over TRAIN.
    if "val" in splits:
        splits["train"], removed["train_vs_val"] = (
            remove_exact_duplicates_against_reference(
                splits["train"],
                splits["val"],
                "train",
                "val",
            )
        )

    total_removed = sum(removed.values())

    if total_removed:
        LOGGER.warning(
            "Exact-duplicate leakage control removed %d lower-priority "
            "duplicate image(s) from non-reference splits.",
            total_removed,
        )
    else:
        LOGGER.info(
            "No exact-duplicate images required removal across splits."
        )

    return removed


# --------------------------------------------------------------------------- #
# Class handling
# --------------------------------------------------------------------------- #

def validate_class_names(
    class_names: Sequence[str],
) -> Dict[str, int]:
    """Verify the configured classes are exactly the required four, in order."""
    if tuple(class_names) != REQUIRED_CLASSES:
        raise ValueError(
            f"class_names must be exactly {list(REQUIRED_CLASSES)} "
            f"(in this order); got {list(class_names)}."
        )

    return {
        name: idx
        for idx, name in enumerate(class_names)
    }


def _child_dirs(path: Path) -> List[Path]:
    return [
        p
        for p in sorted(path.iterdir())
        if p.is_dir() and not p.name.startswith(".")
    ]


def _has_class_dirs(
    path: Path,
    class_names: Sequence[str],
) -> bool:
    return path.is_dir() and all(
        (path / c).is_dir()
        for c in class_names
    )


def verify_class_folders(
    path: Path,
    class_names: Sequence[str],
) -> None:
    """Raise if ``path`` does not contain exactly the expected class folders."""
    if not path.is_dir():
        raise FileNotFoundError(
            f"Directory does not exist: {path}"
        )

    present = sorted(
        p.name
        for p in _child_dirs(path)
    )

    if set(present) != set(class_names):
        raise ValueError(
            f"Directory {path} must contain exactly the class folders "
            f"{sorted(class_names)}; found {present}."
        )


def collect_samples(
    split_dir: Path,
    class_to_idx: Dict[str, int],
) -> List[Sample]:
    """Collect (path, label) pairs from class sub-folders."""
    verify_class_folders(
        split_dir,
        list(class_to_idx),
    )

    samples: List[Sample] = []

    for cls, idx in class_to_idx.items():

        files = sorted(
            p
            for p in (split_dir / cls).rglob("*")
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        if not files:
            raise ValueError(
                f"No images found for class '{cls}' in {split_dir}."
            )

        samples.extend(
            (str(p), idx)
            for p in files
        )

    return samples


# --------------------------------------------------------------------------- #
# Layout discovery and splitting
# --------------------------------------------------------------------------- #

def _find_split_child(
    root: Path,
    aliases: Sequence[str],
    class_names: Sequence[str],
) -> Optional[Path]:

    for child in _child_dirs(root):

        if (
            child.name.lower() in aliases
            and _has_class_dirs(child, class_names)
        ):
            return child

    return None


def locate_dataset_root(
    path: Path,
    class_names: Sequence[str],
    max_depth: int = 3,
) -> Path:
    """Breadth-first search for a dataset root."""

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset path does not exist: {path}"
        )

    queue: List[Tuple[Path, int]] = [(path, 0)]

    while queue:

        current, depth = queue.pop(0)

        if _has_class_dirs(current, class_names):
            return current

        if any(
            _find_split_child(
                current,
                aliases,
                class_names,
            )
            for aliases in SPLIT_ALIASES.values()
        ):
            return current

        if depth < max_depth:
            queue.extend(
                (c, depth + 1)
                for c in _child_dirs(current)
            )

    raise FileNotFoundError(
        f"Could not find a dataset layout under {path}. "
        f"Expected class folders {list(class_names)} directly, "
        "or inside train/val/test sub-folders."
    )


def stratified_split(
    samples: List[Sample],
    held_fraction: float,
    seed: int,
) -> Tuple[List[Sample], List[Sample]]:
    """Ordinary stratified split for samples."""
    if not 0.0 < held_fraction < 1.0:
        raise ValueError(
            f"Split fraction must be in (0, 1); got {held_fraction}."
        )

    labels = [s[1] for s in samples]

    rest, held = train_test_split(
        samples,
        test_size=held_fraction,
        stratify=labels,
        random_state=seed,
    )

    return sorted(rest), sorted(held)


def resolve_splits(
    data_cfg: Dict[str, Any],
    seed: int,
) -> Tuple[Dict[str, List[Sample]], Dict[str, int]]:
    """Resolve leakage-controlled train/val/test sample lists.

    Supported layouts:

      1. Explicit train_dir + test_dir, optional val_dir.
      2. data_dir containing train/val/test folders.
      3. data_dir containing only the four class folders.

    Exact duplicate handling:

      * Official test images are retained.
      * Exact duplicates of test images are removed from train/val.
      * When validation is carved from train, duplicate groups are kept intact.
    """

    class_names = data_cfg["class_names"]
    class_to_idx = validate_class_names(class_names)

    val_fraction = float(
        data_cfg.get("val_fraction", 0.15)
    )

    test_fraction = float(
        data_cfg.get("test_fraction", 0.15)
    )

    train_path = None
    val_path = None
    test_path = None
    flat_path = None

    # ------------------------------------------------------------------ #
    # Locate dataset layout
    # ------------------------------------------------------------------ #

    if (
        data_cfg.get("train_dir")
        or data_cfg.get("test_dir")
    ):

        if not (
            data_cfg.get("train_dir")
            and data_cfg.get("test_dir")
        ):
            raise ValueError(
                "Explicit mode requires both train_dir and "
                "test_dir (val_dir optional)."
            )

        train_path = Path(
            data_cfg["train_dir"]
        )

        test_path = Path(
            data_cfg["test_dir"]
        )

        val_path = (
            Path(data_cfg["val_dir"])
            if data_cfg.get("val_dir")
            else None
        )

    elif data_cfg.get("data_dir"):

        root = locate_dataset_root(
            Path(data_cfg["data_dir"]),
            class_names,
        )

        LOGGER.info(
            "Dataset root resolved to: %s",
            root,
        )

        if _has_class_dirs(root, class_names):

            flat_path = root

        else:

            train_path = _find_split_child(
                root,
                SPLIT_ALIASES["train"],
                class_names,
            )

            val_path = _find_split_child(
                root,
                SPLIT_ALIASES["val"],
                class_names,
            )

            test_path = _find_split_child(
                root,
                SPLIT_ALIASES["test"],
                class_names,
            )

            if (
                train_path is None
                or test_path is None
            ):
                raise ValueError(
                    f"Found split folders under {root} "
                    "but both a train and a test folder "
                    f"are required "
                    f"(train={train_path}, test={test_path})."
                )

    else:

        raise ValueError(
            "No dataset path given. Set data.data_dir "
            "in the YAML or pass --data-dir."
        )

    splits: Dict[str, List[Sample]] = {}

    # ------------------------------------------------------------------ #
    # Case 1: one flat directory
    # ------------------------------------------------------------------ #

    if flat_path is not None:

        LOGGER.warning(
            "Only a single directory was found; creating a "
            "DUPLICATE-AWARE stratified train/val/test split "
            "(seed=%d). Exact duplicate groups will remain "
            "within one split.",
            seed,
        )

        all_samples = collect_samples(
            flat_path,
            class_to_idx,
        )

        groups = build_duplicate_groups(
            all_samples
        )

        validate_duplicate_labels(groups)

        train_val, test = grouped_stratified_split(
            all_samples,
            test_fraction,
            seed,
        )

        train, val = grouped_stratified_split(
            train_val,
            val_fraction / (1.0 - test_fraction),
            seed,
        )

        splits = {
            "train": train,
            "val": val,
            "test": test,
        }

    # ------------------------------------------------------------------ #
    # Case 2: predefined train/test layout
    # ------------------------------------------------------------------ #

    else:

        train = collect_samples(
            train_path,
            class_to_idx,
        )

        test = collect_samples(
            test_path,
            class_to_idx,
        )

        # Protect official TEST first.
        #
        # Any exact duplicate found in TEST is removed from TRAIN.
        train, removed_train_test = (
            remove_exact_duplicates_against_reference(
                train,
                test,
                "train",
                "test",
            )
        )

        if removed_train_test:
            LOGGER.warning(
                "TRAIN lost %d image(s) because identical "
                "copies are already present in TEST.",
                removed_train_test,
            )

        if val_path is not None:

            val = collect_samples(
                val_path,
                class_to_idx,
            )

            # Protect TEST over VALIDATION.
            val, removed_val_test = (
                remove_exact_duplicates_against_reference(
                    val,
                    test,
                    "val",
                    "test",
                )
            )

            # Protect VALIDATION over TRAIN.
            train, removed_train_val = (
                remove_exact_duplicates_against_reference(
                    train,
                    val,
                    "train",
                    "val",
                )
            )

            LOGGER.info(
                "Predefined split duplicate control: "
                "removed train/test=%d, val/test=%d, train/val=%d.",
                removed_train_test,
                removed_val_test,
                removed_train_val,
            )

        else:

            LOGGER.warning(
                "No validation folder found; creating a "
                "DUPLICATE-AWARE stratified %.0f%% validation split "
                "from TRAIN (seed=%d). Exact duplicate groups will "
                "never be split between TRAIN and VAL. "
                "The TEST split is preserved.",
                val_fraction * 100,
                seed,
            )

            # Crucial difference from the old implementation:
            # this is GROUPED by MD5 rather than image-by-image.
            train, val = grouped_stratified_split(
                train,
                val_fraction,
                seed,
            )

        splits = {
            "train": train,
            "val": val,
            "test": test,
        }

    # ------------------------------------------------------------------ #
    # Final safety pass
    # ------------------------------------------------------------------ #

    LOGGER.info(
        "Running final exact-duplicate leakage check..."
    )

    final_duplicate_audit = audit_duplicates(
        splits
    )

    if final_duplicate_audit["duplicates_across_splits"] != 0:

        raise RuntimeError(
            "Exact duplicate leakage remains after leakage-controlled "
            "split construction. Training has been stopped because "
            "the final split is not safe."
        )

    LOGGER.info(
        "FINAL LEAKAGE CHECK PASSED: "
        "0 exact-duplicate groups occur across splits."
    )

    return splits, class_to_idx


# --------------------------------------------------------------------------- #
# Audit
# --------------------------------------------------------------------------- #

def audit_duplicates(
    splits: Dict[str, List[Sample]],
) -> Dict[str, Any]:
    """Audit exact duplicate groups within and across splits."""

    seen: Dict[str, List[Tuple[str, str, int]]] = defaultdict(list)

    for split, samples in splits.items():

        for path, label in samples:

            digest = file_md5(path)

            seen[digest].append(
                (split, path, label)
            )

    cross_groups: Dict[
        str,
        List[Tuple[str, str, int]]
    ] = {}

    within_groups: Dict[
        str,
        List[Tuple[str, str, int]]
    ] = {}

    for digest, items in seen.items():

        split_names = {
            item[0]
            for item in items
        }

        if len(split_names) > 1:

            cross_groups[digest] = items

        elif len(items) > 1:

            within_groups[digest] = items

    cross = len(cross_groups)
    within = len(within_groups)

    cross_images = sum(
        len(items)
        for items in cross_groups.values()
    )

    within_images = sum(
        len(items)
        for items in within_groups.values()
    )

    if cross:

        LOGGER.error(
            "EXACT DUPLICATE LEAKAGE: %d groups "
            "(%d images) appear across splits.",
            cross,
            cross_images,
        )

        for digest, items in list(
            cross_groups.items()
        )[:10]:

            LOGGER.error(
                "Cross-split duplicate group MD5=%s:",
                digest,
            )

            for split, path, label in items:

                LOGGER.error(
                    "  split=%s label=%d path=%s",
                    split,
                    label,
                    path,
                )

    else:

        LOGGER.info(
            "No exact duplicates found across splits."
        )

    if within:

        LOGGER.info(
            "%d exact-duplicate groups "
            "(%d images) exist inside a single split. "
            "These are retained together and do not "
            "constitute cross-split leakage.",
            within,
            within_images,
        )

    return {
        "duplicates_across_splits": cross,
        "duplicate_images_across_splits": cross_images,
        "duplicate_groups_within_split": within,
        "duplicate_images_within_split": within_images,
        "cross_split_groups": cross_groups,
        "within_split_groups": within_groups,
    }


def log_dataset_audit(
    splits: Dict[str, List[Sample]],
    class_names: Sequence[str],
) -> Dict[str, Any]:
    """Log and return the number of images per class and per split."""

    audit: Dict[str, Any] = {
        "total_images": sum(
            len(v)
            for v in splits.values()
        ),
        "splits": {},
    }

    LOGGER.info(
        "=== DATASET AUDIT ==="
    )

    LOGGER.info(
        "Total images: %d",
        audit["total_images"],
    )

    totals: Counter = Counter()

    for split, samples in splits.items():

        counts = Counter(
            label
            for _, label in samples
        )

        totals.update(counts)

        per_class = {
            class_names[i]: int(
                counts.get(i, 0)
            )
            for i in range(
                len(class_names)
            )
        }

        audit["splits"][split] = {
            "n": len(samples),
            "per_class": per_class,
        }

        dist = ", ".join(
            f"{k}={v} "
            f"({v / max(len(samples), 1):.1%})"
            for k, v in per_class.items()
        )

        LOGGER.info(
            "%-5s n=%-6d %s",
            split,
            len(samples),
            dist,
        )

    audit["per_class_total"] = {
        class_names[i]: int(
            totals.get(i, 0)
        )
        for i in range(
            len(class_names)
        )
    }

    LOGGER.info(
        "Images per class (all splits): %s",
        audit["per_class_total"],
    )

    return audit


# --------------------------------------------------------------------------- #
# Transforms and dataset
# --------------------------------------------------------------------------- #

def build_transforms(
    image_size: int,
    aug_cfg: Dict[str, Any],
    train: bool,
) -> transforms.Compose:
    """Build train or deterministic evaluation transforms."""

    resize = transforms.Resize(
        (image_size, image_size)
    )

    to_tensor = transforms.ToTensor()

    normalize = transforms.Normalize(
        IMAGENET_MEAN,
        IMAGENET_STD,
    )

    if not train:

        return transforms.Compose([
            resize,
            to_tensor,
            normalize,
        ])

    bilinear = transforms.InterpolationMode.BILINEAR

    return transforms.Compose([
        resize,

        transforms.RandomHorizontalFlip(
            p=float(
                aug_cfg["hflip_prob"]
            )
        ),

        transforms.RandomRotation(
            degrees=float(
                aug_cfg["rotation_degrees"]
            ),
            interpolation=bilinear,
        ),

        transforms.RandomAffine(
            degrees=0,
            translate=(
                float(
                    aug_cfg["translate"]
                ),
            ) * 2,
            scale=(
                float(
                    aug_cfg["scale_min"]
                ),
                float(
                    aug_cfg["scale_max"]
                ),
            ),
            interpolation=bilinear,
        ),

        transforms.ColorJitter(
            brightness=float(
                aug_cfg["brightness"]
            ),
            contrast=float(
                aug_cfg["contrast"]
            ),
        ),

        to_tensor,
        normalize,
    ])


class BrainTumorDataset(Dataset):
    """Returns (image (3,H,W), label, dataset_index)."""

    def __init__(
        self,
        samples: List[Sample],
        class_names: Sequence[str],
        transform: transforms.Compose,
    ) -> None:

        self.samples = samples
        self.class_names = list(
            class_names
        )
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(
        self,
        idx: int,
    ) -> Tuple[torch.Tensor, int, int]:

        path, label = self.samples[idx]

        with Image.open(path) as img:

            image = img.convert("RGB")

        return (
            self.transform(image),
            label,
            idx,
        )


# --------------------------------------------------------------------------- #
# DataLoaders
# --------------------------------------------------------------------------- #

def seed_worker(worker_id: int) -> None:
    """Seed NumPy and random inside each DataLoader worker."""

    worker_seed = (
        torch.initial_seed()
        % (2 ** 32)
    )

    np.random.seed(
        worker_seed
    )

    random.seed(
        worker_seed
    )


def build_datasets_and_loaders(
    cfg: Dict[str, Any],
    splits: Dict[str, List[Sample]],
    seed: int,
    pin_memory: bool,
) -> Tuple[
    Dict[str, BrainTumorDataset],
    Dict[str, DataLoader],
]:
    """Create datasets and loaders for train/val/test."""

    data_cfg = cfg["data"]
    tr_cfg = cfg["training"]

    class_names = data_cfg[
        "class_names"
    ]

    image_size = int(
        data_cfg["image_size"]
    )

    datasets = {
        name: BrainTumorDataset(
            splits[name],
            class_names,
            build_transforms(
                image_size,
                cfg["augmentation"],
                train=(name == "train"),
            ),
        )
        for name in (
            "train",
            "val",
            "test",
        )
    }

    generator = torch.Generator()

    generator.manual_seed(seed)

    num_workers = int(
        tr_cfg["num_workers"]
    )

    batch_size = int(
        tr_cfg["batch_size"]
    )

    sampler = None

    if data_cfg.get(
        "weighted_sampling",
        False,
    ):

        labels = np.array([
            s[1]
            for s in splits["train"]
        ])

        counts = np.bincount(
            labels,
            minlength=len(class_names),
        ).astype(np.float64)

        weights = (
            1.0
            / counts[labels]
        )

        sampler = WeightedRandomSampler(
            torch.as_tensor(
                weights,
                dtype=torch.double,
            ),
            num_samples=len(weights),
            replacement=True,
            generator=generator,
        )

        LOGGER.info(
            "Using WeightedRandomSampler "
            "(inverse class frequency) "
            "for training."
        )

    def make(
        name: str,
        shuffle: bool,
        sampler_: Optional[Any] = None,
    ) -> DataLoader:

        return DataLoader(
            datasets[name],
            batch_size=batch_size,
            shuffle=(
                shuffle
                and sampler_ is None
            ),
            sampler=sampler_,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=seed_worker,
            generator=generator,
            persistent_workers=(
                num_workers > 0
            ),
        )

    loaders = {
        "train": make(
            "train",
            True,
            sampler,
        ),
        "val": make(
            "val",
            False,
        ),
        "test": make(
            "test",
            False,
        ),
    }

    return datasets, loaders