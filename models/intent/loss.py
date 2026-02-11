from __future__ import annotations

from typing import Optional
import torch
import torch.nn.functional as F


# ============================================================
# Standard Cross-Entropy Loss
# ============================================================

def intent_cross_entropy_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_weights: Optional[torch.Tensor] = None,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """
    Compute cross-entropy loss for intent classification.

    Args:
        logits: Tensor[batch_size, num_classes]
        targets: Tensor[batch_size]
        class_weights: Optional Tensor[num_classes]
        label_smoothing: Float in [0, 1)

    Returns:
        Scalar loss tensor
    """
    return F.cross_entropy(
        logits,
        targets,
        weight=class_weights,
        label_smoothing=label_smoothing,
    )


# ============================================================
# Focal Loss (Optional, for heavy imbalance)
# ============================================================

def intent_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    alpha: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Compute focal loss for intent classification.

    Useful when:
    - Long-tail intent distribution
    - Rare intents matter disproportionately

    Args:
        logits: Tensor[batch_size, num_classes]
        targets: Tensor[batch_size]
        gamma: Focusing parameter
        alpha: Optional class weighting tensor

    Returns:
        Scalar loss tensor
    """
    log_probs = F.log_softmax(logits, dim=1)
    probs = torch.exp(log_probs)

    targets_one_hot = F.one_hot(
        targets, num_classes=logits.size(1)
    ).float()

    pt = (probs * targets_one_hot).sum(dim=1)
    focal_weight = (1.0 - pt).pow(gamma)

    loss = -(
        focal_weight
        * (log_probs * targets_one_hot).sum(dim=1)
    )

    if alpha is not None:
        alpha_weight = alpha[targets]
        loss = alpha_weight * loss

    return loss.mean()


# ============================================================
# Unified Loss Selector
# ============================================================

def compute_intent_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    loss_type: str = "cross_entropy",
    class_weights: Optional[torch.Tensor] = None,
    label_smoothing: float = 0.0,
    focal_gamma: float = 2.0,
) -> torch.Tensor:
    """
    Unified entrypoint for intent loss computation.

    loss_type:
        - 'cross_entropy'
        - 'focal'

    This abstraction allows:
    - Config-driven loss switching
    - Clean trainer code
    """
    if loss_type == "cross_entropy":
        return intent_cross_entropy_loss(
            logits,
            targets,
            class_weights=class_weights,
            label_smoothing=label_smoothing,
        )

    if loss_type == "focal":
        return intent_focal_loss(
            logits,
            targets,
            gamma=focal_gamma,
            alpha=class_weights,
        )

    raise ValueError(f"Unknown loss_type: {loss_type}")
