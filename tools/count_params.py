"""Count PAM-Mamba parameters and compute for a 256-position input.

    python tools/count_params.py --config configs/charades_i3d.yaml

Prints the parameter and MAC counts from ``thop.profile`` (the values reported in
the paper), the number of parameters from ``model.parameters()``, and FLOPs from
``torch.utils.flop_counter``.
"""

import argparse
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pam_mamba.model import PAMMamba  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--length", type=int, default=256)
    args = p.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    model = PAMMamba(num_classes=cfg["data"]["num_classes"], **cfg["model"]).eval()
    x = torch.randn(1, cfg["model"]["in_feat_dim"], args.length, 1, 1)

    exact = sum(p.numel() for p in model.parameters())
    print(f"exact parameters           : {exact / 1e6:.2f} M")
    try:
        from thop import profile

        macs, params = profile(model, inputs=(x,), verbose=False)
        print(f"thop parameters            : {params / 1e6:.2f} M")
        print(f"thop MACs (reported GFLOPs): {macs / 1e9:.2f} G")
    except ImportError:
        print("thop not installed: pip install thop")
    from torch.utils.flop_counter import FlopCounterMode

    with FlopCounterMode(display=False) as counter, torch.no_grad():
        model(x)
    print(f"torch FLOPs                : {counter.get_total_flops() / 1e9:.2f} G")


if __name__ == "__main__":
    main()
