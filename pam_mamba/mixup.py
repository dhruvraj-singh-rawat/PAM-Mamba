"""Uncertainty-Based Mixup (Sec. 3.5 of the paper).

For the first ``transition_epoch`` epochs, clips are mixed with random partners.
After that, the model scores the batch without gradients, clips are ranked by
mean binary entropy, and, if the entropy range in the batch exceeds
``threshold``, the most uncertain clip is paired with the least uncertain one
(reversed order). Otherwise a random permutation is used. Inputs and frame-level
targets are mixed with the same lambda ~ Beta(alpha, alpha). With batch size 1,
mixup is the identity.
"""

import numpy as np
import torch

from .model import combine_logits


def binary_entropy(logits):
    probs = torch.clamp(torch.sigmoid(logits), min=1e-8, max=1 - 1e-8)
    entropy = -(probs * torch.log(probs) + (1 - probs) * torch.log(1 - probs))
    return entropy.mean(dim=-1)  # mean over classes -> (B, T)


def random_mixup(inputs, labels, alpha):
    lam = np.random.beta(alpha, alpha)
    index = torch.randperm(inputs.size(0)).to(inputs.device)
    return lam * inputs + (1 - lam) * inputs[index], lam * labels + (1 - lam) * labels[index]


def uncertainty_mixup(inputs, labels, model, alpha, threshold):
    if inputs.size(0) < 2:
        return inputs, labels
    with torch.no_grad():
        model.eval()
        coarse_logits, fine_logits = model(inputs)
        uncertainty = binary_entropy(combine_logits(coarse_logits, fine_logits)).mean(dim=1)
        model.train()
    _, sorted_indices = torch.sort(uncertainty, descending=True)
    if (uncertainty[sorted_indices[0]] - uncertainty[sorted_indices[-1]]) > threshold:
        lam = np.random.beta(alpha, alpha)
        partners = torch.flip(sorted_indices, [0])
        return lam * inputs + (1 - lam) * inputs[partners], lam * labels + (1 - lam) * labels[partners]
    return random_mixup(inputs, labels, alpha)
