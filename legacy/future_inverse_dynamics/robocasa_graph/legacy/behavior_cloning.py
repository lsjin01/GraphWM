"""Compatibility helpers for the pre-refactor behavior-cloning path."""

import torch
import torch.nn.functional as F


def masked_action_l1(pred, target, action_mask):
    """Mean absolute action error over valid (non-padding) chunk entries."""
    loss = F.l1_loss(pred, target, reduction="none")
    weight = action_mask[..., None].to(loss.dtype)
    return (loss * weight).sum() / (weight.sum().clamp_min(1) * loss.shape[-1])

__all__ = ["masked_action_l1"]
