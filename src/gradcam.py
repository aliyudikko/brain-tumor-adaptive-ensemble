## FILE: src/gradcam.py
"""Grad-CAM for the DenseNet201, EfficientNetV2-S and ConvNeXt-Tiny branches.
The target layer of each backbone is discovered automatically (no hardcoded layer names):
a dummy forward pass hooks every sub-module, and the last 4-D feature map with spatial
size > 1 is selected, i.e. the final convolutional feature map before global pooling.
Among modules producing that identical tensor, the innermost one is chosen.

CAMs are computed w.r.t. the logit of the ENSEMBLE (full model), so each backbone's map shows
which regions drove the final decision through that branch's projection and the fusion.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from .dataset import BrainTumorDataset, IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from .models import AdaptiveEnsembleNet, BRANCH_SYMBOLS  # noqa: E402

LOGGER = logging.getLogger(__name__)
BRANCH_TITLES = {"densenet": "DenseNet201", "efficientnet": "EfficientNetV2-S", "convnext": "ConvNeXt-Tiny"}


@torch.no_grad()
def discover_target_layer(backbone: nn.Module, image_size: int, device: torch.device) -> Tuple[str, nn.Module]:
    """Find the last convolutional feature-map module of a timm backbone."""
    records: List[Tuple[str, nn.Module, torch.Tensor]] = []
    handles = []

    def make_hook(name: str, module: nn.Module):
        def hook(_m, _inp, out):
            if isinstance(out, torch.Tensor) and out.ndim == 4 and out.shape[-1] > 1 and out.shape[-2] > 1:
                records.append((name, module, out.detach()))  # keep a reference so memory is not reused
        return hook

    for name, module in backbone.named_modules():
        if name:
            handles.append(module.register_forward_hook(make_hook(name, module)))
    was_training = backbone.training
    backbone.eval()
    try:
        backbone(torch.zeros(1, 3, image_size, image_size, device=device))
    finally:
        for h in handles:
            h.remove()
        backbone.train(was_training)
    if not records:
        raise RuntimeError("No 4-D convolutional feature map found in the backbone.")
    last_tensor = records[-1][2]
    for name, module, tensor in records:  # first (innermost) module that produced the final map
        if tensor.data_ptr() == last_tensor.data_ptr() and tensor.shape == last_tensor.shape:
            return name, module
    return records[-1][0], records[-1][1]


class EnsembleGradCAM:
    """Grad-CAM for all active branches of an :class:`AdaptiveEnsembleNet`."""

    def __init__(self, model: AdaptiveEnsembleNet, image_size: int, device: torch.device) -> None:
        self.model = model
        self.device = device
        self.image_size = image_size
        self.targets: Dict[str, Tuple[str, nn.Module]] = {}
        for branch in model.branches:
            name, module = discover_target_layer(model.backbones[branch], image_size, device)
            self.targets[branch] = (name, module)
            LOGGER.info("Grad-CAM target layer [%s / %s]: backbone.%s (%s)",
                        branch, model.backbone_names[branch], name, type(module).__name__)

    def compute(self, image: torch.Tensor, class_index: Optional[int] = None) -> Dict[str, Any]:
        """image: (1, 3, H, W). Returns CAMs in [0,1] per branch plus prediction details."""
        if image.ndim != 4 or image.shape[0] != 1:
            raise ValueError(f"Expected image of shape (1,3,H,W); got {tuple(image.shape)}.")
        self.model.eval()
        activations: Dict[str, torch.Tensor] = {}
        handles = []
        for branch, (_, module) in self.targets.items():
            handles.append(module.register_forward_hook(
                lambda _m, _i, out, b=branch: activations.__setitem__(b, out)))
        try:
            with torch.enable_grad():
                logits, attn = self.model(image.to(self.device))
                probs = torch.softmax(logits.detach().float(), dim=1)[0]
                target = int(probs.argmax()) if class_index is None else int(class_index)
                branches = list(self.targets)
                grads = torch.autograd.grad(logits[0, target], [activations[b] for b in branches])
        finally:
            for h in handles:
                h.remove()
        cams: Dict[str, np.ndarray] = {}
        for branch, grad in zip(branches, grads):
            act = activations[branch].detach()
            weights = grad.mean(dim=(2, 3), keepdim=True)                 # (1, C, 1, 1)
            cam = F.relu((weights * act).sum(dim=1, keepdim=True))        # (1, 1, h, w)
            cam = F.interpolate(cam, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
            cam = cam[0, 0].cpu().numpy()
            cam = (cam - cam.min()) / (cam.max() - cam.min()) if cam.max() > cam.min() else np.zeros_like(cam)
            cams[branch] = cam
        return {
            "cams": cams,
            "pred": int(probs.argmax()),
            "confidence": float(probs.max()),
            "attn": None if attn is None else attn[0].detach().float().cpu().numpy(),
        }


def denormalize(image: torch.Tensor) -> np.ndarray:
    """(3,H,W) normalised tensor -> (H,W,3) float image in [0,1]."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (image.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def select_samples(df: pd.DataFrame, class_names: Sequence[str], per_class: int,
                   num_misclassified: int, seed: int) -> List[Tuple[int, str]]:
    """Deterministically pick correctly classified samples per class plus misclassified ones."""
    rng = np.random.RandomState(seed)
    chosen: List[Tuple[int, str]] = []
    for cls in class_names:
        sub = df[(df["true_class"] == cls) & (df["correct"])]
        n = min(per_class, len(sub))
        if n:
            chosen += [(int(i), "correct") for i in rng.choice(sub["dataset_index"].values, n, replace=False)]
    wrong = df[~df["correct"]]
    n = min(num_misclassified, len(wrong))
    if n:
        chosen += [(int(i), "misclassified") for i in rng.choice(wrong["dataset_index"].values, n, replace=False)]
    return chosen


def generate_gradcam_visualizations(
    model: AdaptiveEnsembleNet, dataset: BrainTumorDataset, predictions: pd.DataFrame,
    out_dir: Path, class_names: Sequence[str], device: torch.device, image_size: int,
    samples_per_class: int, num_misclassified: int, seed: int,
) -> int:
    """Save figures: original MRI + one Grad-CAM overlay per branch, with labels and alphas."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gradcam = EnsembleGradCAM(model, image_size, device)
    selected = select_samples(predictions, class_names, samples_per_class, num_misclassified, seed)
    cmap = plt.get_cmap("jet")
    for idx, tag in selected:
        image, label, _ = dataset[idx]
        result = gradcam.compute(image.unsqueeze(0))
        base = denormalize(image)
        branches = list(result["cams"])
        fig, axes = plt.subplots(1, 1 + len(branches), figsize=(3.6 * (1 + len(branches)), 4.6))
        axes = np.atleast_1d(axes)
        axes[0].imshow(base)
        axes[0].set_title("Original MRI")
        for ax, branch in zip(axes[1:], branches):
            heat = cmap(result["cams"][branch])[..., :3]
            ax.imshow(np.clip(0.55 * base + 0.45 * heat, 0, 1))
            ax.set_title(f"Grad-CAM: {BRANCH_TITLES[branch]}")
        for ax in axes:
            ax.axis("off")
        title = (f"True: {class_names[label]} | Pred: {class_names[result['pred']]} "
                 f"(p={result['confidence']:.3f}) [{tag}]")
        if result["attn"] is not None:
            a = result["attn"]
            title += f"\nalpha_D={a[0]:.3f}  alpha_E={a[1]:.3f}  alpha_C={a[2]:.3f}  (learned fusion contribution weights)"
        fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        name = f"{tag}_idx{idx}_{class_names[label]}_as_{class_names[result['pred']]}.png"
        fig.savefig(out_dir / name, dpi=150)
        plt.close(fig)
    LOGGER.info("Saved %d Grad-CAM figures to %s", len(selected), out_dir)
    return len(selected)
