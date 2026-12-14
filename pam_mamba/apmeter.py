"""Per-class average precision, as in the PAT codebase
(https://github.com/faeghehsardari/PAT-ICCVW, apmeter.py). This version avoids
deprecated PyTorch calls and gives identical values.
"""

import torch


class Meter(object):
    def reset(self):
        pass

    def add(self, *args, **kwargs):
        pass

    def value(self, *args, **kwargs):
        pass


class APMeter(Meter):
    """
    The APMeter measures the average precision per class.
    This is a modernized version that avoids deprecated PyTorch functions.
    """

    def __init__(self):
        super(APMeter, self).__init__()
        self.reset()

    def reset(self):
        """Resets the meter to its initial state."""
        self.scores_list = []
        self.targets_list = []

    def add(self, output, target, weight=None):
        """
        Args:
            output (Numpy array or Tensor): An N x C array of scores.
            target (Numpy array or Tensor): An N x C array of ground-truth labels.
        """
        # Ensure inputs are tensors
        if not torch.is_tensor(output):
            output = torch.from_numpy(output)
        if not torch.is_tensor(target):
            target = torch.from_numpy(target)

        # Add tensors to the lists
        self.scores_list.append(output.float())
        self.targets_list.append(target.long())

    def value(self):
        """
        Computes the Average Precision for each class.
        Returns:
            ap (Tensor): A C-element tensor with the AP for each class.
        """
        if not self.scores_list:
            return torch.zeros(0)

        # Concatenate all batches into single tensors
        scores = torch.cat(self.scores_list, dim=0)
        targets = torch.cat(self.targets_list, dim=0)

        if scores.numel() == 0:
            return torch.zeros(targets.size(1))

        # Initialize AP tensor
        ap = torch.zeros(scores.size(1))

        # Create a rank tensor for precision calculation
        rg = torch.arange(1, scores.size(0) + 1).float()

        # Calculate AP for each class
        for k in range(scores.size(1)):
            scores_k = scores[:, k]
            targets_k = targets[:, k]

            # Sort scores in descending order
            _, sortind = torch.sort(scores_k, 0, descending=True)

            truth = targets_k[sortind]

            # Calculate cumulative true positives
            tp = truth.float().cumsum(0)

            # Calculate precision
            precision = tp.div(rg)

            # Calculate the AP for class k
            # Use .bool() for modern boolean indexing
            ap[k] = precision[truth.bool()].sum() / max(truth.sum(), 1)

        return ap
