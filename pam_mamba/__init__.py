"""PAM-Mamba for Dense Action Detection: How Temporal Coverage Changes Evaluation (arXiv:2611.00423)."""

from .model import PAMMamba, combine_logits

__all__ = ["PAMMamba", "combine_logits"]
