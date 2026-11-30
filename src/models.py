## FILE: src/models.py
"""Backbones, feature projections, adaptive attention fusion and the model factory.

Branch symbols used throughout: D = DenseNet201, E = EfficientNetV2-S, C = ConvNeXt-Tiny.
The attention weights are *learned, sample-dependent contribution weights* assigned by
the fusion mechanism to the three backbone representations. They are not uncertainty,
confidence or clinical reliability.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import timm
import torch
import torch.nn as nn

LOGGER = logging.getLogger(__name__)

BRANCH_ORDER: Tuple[str, ...] = ("densenet", "efficientnet", "convnext")
BRANCH_SYMBOLS: Dict[str, str] = {"densenet": "D", "efficientnet": "E", "convnext": "C"}
DEFAULT_BACKBONE_NAMES: Dict[str, str] = {
    "densenet": "densenet201",
    "efficientnet": "tf_efficientnetv2_s.in21k_ft_in1k",
    "convnext": "convnext_tiny",
}
# Only used if the requested model/weights are unavailable in the installed timm.
FALLBACK_NAMES: Dict[str, List[str]] = {
    "densenet": [],
    "efficientnet": ["efficientnetv2_s", "tf_efficientnetv2_s"],
    "convnext": [],
}
THREE_BRANCH_MODES: Tuple[str, ...] = ("adaptive", "concat", "average")
SINGLE_MODES: Dict[str, str] = {
    "single_densenet": "densenet",
    "single_efficientnet": "efficientnet",
    "single_convnext": "convnext",
}
ALL_MODES: Tuple[str, ...] = THREE_BRANCH_MODES + tuple(SINGLE_MODES)


def _is_available(name: str, pretrained: bool) -> bool:
    """Check whether a timm architecture (and pretrained tag if given) exists."""
    arch = name.split(".")[0]
    if arch not in timm.list_models():
        return False
    if pretrained and "." in name:
        return len(timm.list_models(name, pretrained=True)) > 0
    return True


def create_backbone(branch: str, pretrained: bool, primary_name: Optional[str] = None) -> Tuple[nn.Module, str]:
    """Instantiate a timm backbone with ``num_classes=0`` (pooled features).

    Returns the module and the name that was ACTUALLY instantiated (logged).
    """
    primary = primary_name or DEFAULT_BACKBONE_NAMES[branch]
    candidates = [primary] + [c for c in FALLBACK_NAMES[branch] if c != primary]
    errors: List[str] = []
    for i, name in enumerate(candidates):
        if not _is_available(name, pretrained):
            msg = f"'{name}' not available in timm {timm.__version__}"
            errors.append(msg)
            LOGGER.warning("[%s] %s%s", branch, msg, "; trying fallback." if i < len(candidates) - 1 else ".")
            continue
        try:
            model = timm.create_model(name, pretrained=pretrained, num_classes=0)
        except (RuntimeError, ValueError, KeyError) as exc:
            errors.append(f"'{name}': {exc}")
            LOGGER.warning("[%s] failed to create '%s' (%s)", branch, name, exc)
            continue
        if name != primary:
            LOGGER.warning("[%s] FALLBACK ACTIVE: requested '%s' but instantiated '%s'.", branch, primary, name)
        LOGGER.info("[%s] instantiated timm model '%s' (pretrained=%s, num_features=%d)",
                    branch, name, pretrained, model.num_features)
        return model, name
    raise RuntimeError(f"Could not create backbone for '{branch}'. Attempts: {errors}")


class FeatureProjection(nn.Module):
    """Linear(native_dim -> out_dim) -> LayerNorm -> GELU -> Dropout."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU(), nn.Dropout(dropout)
        )

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        # f: (B, native_dim) -> (B, out_dim)
        return self.net(f)


class AdaptiveAttentionFusion(nn.Module):
    """Adaptive attention fusion over three 512-D branch representations.

    s_i = v^T tanh(W z_i + b);  alpha = softmax(s, dim=1);  z_fused = sum_i alpha_i z_i
    The scoring parameters (W, b, v) are shared across branches, as in the equation.
    """

    def __init__(self, feature_dim: int = 512, hidden_dim: int = 128) -> None:
        super().__init__()
        self.W = nn.Linear(feature_dim, hidden_dim)       # W z + b
        self.v = nn.Linear(hidden_dim, 1, bias=False)     # v^T (.)

    def forward(self, z_d: torch.Tensor, z_e: torch.Tensor, z_c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # z_d, z_e, z_c: (B, 512)
        z = torch.stack([z_d, z_e, z_c], dim=1)                  # (B, 3, 512)
        scores = self.v(torch.tanh(self.W(z))).squeeze(-1)       # (B, 3)  raw s_i
        attention_weights = torch.softmax(scores, dim=1)         # (B, 3)  alpha, rows sum to 1
        z_fused = (attention_weights.unsqueeze(-1) * z).sum(1)   # (B, 512)
        return z_fused, attention_weights


class ClassificationHead(nn.Module):
    """Linear(in -> hidden) -> GELU -> Dropout -> Linear(hidden -> num_classes)."""

    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)  # (B, in_dim) -> (B, num_classes)


class AdaptiveEnsembleNet(nn.Module):
    """Configurable ensemble / baseline network.

    ``forward(x)`` returns ``(logits, attention_weights)``. ``attention_weights`` is
    ``(B, 3)`` in adaptive mode (order D, E, C) and ``None`` in every other mode.
    """

    def __init__(
        self,
        mode: str,
        num_classes: int = 4,
        pretrained: bool = True,
        projection_dim: int = 512,
        attention_hidden_dim: int = 128,
        fusion_dropout: float = 0.2,
        head_hidden_dim: int = 256,
        head_dropout: float = 0.3,
        backbone_names: Optional[Dict[str, str]] = None,
    ) -> None:
        super().__init__()
        if mode not in ALL_MODES:
            raise ValueError(f"Unknown mode '{mode}'. Choose from {ALL_MODES}.")
        self.mode = mode
        self.projection_dim = projection_dim
        self.branches: Tuple[str, ...] = BRANCH_ORDER if mode in THREE_BRANCH_MODES else (SINGLE_MODES[mode],)
        names = backbone_names or {}

        self.backbones = nn.ModuleDict()
        self.projections = nn.ModuleDict()
        self.backbone_names: Dict[str, str] = {}
        self.feature_dims: Dict[str, int] = {}
        for branch in self.branches:
            backbone, actual = create_backbone(branch, pretrained, names.get(branch))
            native_dim = int(backbone.num_features)  # discovered dynamically, never hardcoded
            self.backbones[branch] = backbone
            self.projections[branch] = FeatureProjection(native_dim, projection_dim, fusion_dropout)
            self.backbone_names[branch] = actual
            self.feature_dims[branch] = native_dim

        self.fusion: Optional[AdaptiveAttentionFusion] = (
            AdaptiveAttentionFusion(projection_dim, attention_hidden_dim) if mode == "adaptive" else None
        )
        head_in = projection_dim * 3 if mode == "concat" else projection_dim
        self.head = ClassificationHead(head_in, head_hidden_dim, num_classes, head_dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # x: (B, 3, 224, 224)
        attention_weights: Optional[torch.Tensor] = None
        if self.mode in THREE_BRANCH_MODES:
            f_d = self.backbones["densenet"](x)        # (B, native_dense_dim)
            f_e = self.backbones["efficientnet"](x)    # (B, native_eff_dim)
            f_c = self.backbones["convnext"](x)        # (B, native_conv_dim)
            z_d = self.projections["densenet"](f_d)    # (B, 512)
            z_e = self.projections["efficientnet"](f_e)  # (B, 512)
            z_c = self.projections["convnext"](f_c)    # (B, 512)
            if self.mode == "adaptive":
                # scores: (B, 3) -> attention_weights: (B, 3) -> z_fused: (B, 512)
                z_fused, attention_weights = self.fusion(z_d, z_e, z_c)
            elif self.mode == "concat":
                z_fused = torch.cat([z_d, z_e, z_c], dim=1)          # (B, 1536)
            else:  # average
                z_fused = (z_d + z_e + z_c) / 3.0                    # (B, 512)
        else:
            branch = self.branches[0]
            f = self.backbones[branch](x)              # (B, native_dim)
            z_fused = self.projections[branch](f)      # (B, 512)
        logits = self.head(z_fused)                    # (B, num_classes) = (B, 4)
        return logits, attention_weights

    def describe(self) -> Dict[str, Any]:
        """Serializable description of the instantiated architecture."""
        return {"mode": self.mode, "backbones": self.backbone_names, "native_feature_dims": self.feature_dims,
                "projection_dim": self.projection_dim}


def build_model(cfg: Dict[str, Any], mode: str) -> AdaptiveEnsembleNet:
    """Model factory from the configuration dictionary."""
    m = cfg["model"]
    return AdaptiveEnsembleNet(
        mode=mode,
        num_classes=int(cfg["data"]["num_classes"]),
        pretrained=bool(m["pretrained"]),
        projection_dim=int(m["projection_dim"]),
        attention_hidden_dim=int(m["attention_hidden_dim"]),
        fusion_dropout=float(m["fusion_dropout"]),
        head_hidden_dim=int(m["head_hidden_dim"]),
        head_dropout=float(m["head_dropout"]),
        backbone_names=m.get("backbone_names"),
    )


def get_parameter_groups(
    model: AdaptiveEnsembleNet, backbone_lr: float, fusion_lr: float, head_lr: float, weight_decay: float
) -> List[Dict[str, Any]]:
    """Differential-LR parameter groups: backbones / projections+fusion / head."""
    fusion_params = list(model.projections.parameters())
    if model.fusion is not None:
        fusion_params += list(model.fusion.parameters())
    groups = [
        {"name": "backbones", "params": list(model.backbones.parameters()), "lr": backbone_lr, "weight_decay": weight_decay},
        {"name": "projection_fusion", "params": fusion_params, "lr": fusion_lr, "weight_decay": weight_decay},
        {"name": "head", "params": list(model.head.parameters()), "lr": head_lr, "weight_decay": weight_decay},
    ]
    covered = sum(p.numel() for g in groups for p in g["params"])
    total = sum(p.numel() for p in model.parameters())
    if covered != total:
        raise RuntimeError(f"Parameter groups cover {covered} params but model has {total}.")
    return groups


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


@torch.no_grad()
def verify_model_shapes(model: AdaptiveEnsembleNet, image_size: int, num_classes: int, device: torch.device) -> None:
    """Sanity-check output shapes and that attention rows sum to one."""
    was_training = model.training
    model.eval()
    x = torch.randn(2, 3, image_size, image_size, device=device)
    logits, attn = model(x)
    if tuple(logits.shape) != (2, num_classes):
        raise AssertionError(f"logits shape {tuple(logits.shape)} != (2, {num_classes})")
    if model.mode == "adaptive":
        if tuple(attn.shape) != (2, 3):
            raise AssertionError(f"attention shape {tuple(attn.shape)} != (2, 3)")
        if not torch.allclose(attn.sum(1), torch.ones(2, device=device), atol=1e-5):
            raise AssertionError("Attention weights do not sum to 1.")
    elif attn is not None:
        raise AssertionError("Non-adaptive modes must return attention_weights=None.")
    LOGGER.info("Shape check passed: logits %s, attention %s", tuple(logits.shape),
                None if attn is None else tuple(attn.shape))
    model.train(was_training)

