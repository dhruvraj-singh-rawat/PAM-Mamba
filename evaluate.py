"""Evaluate a PAM-Mamba checkpoint with the PAT evaluation protocol.

    python evaluate.py --config configs/charades_i3d.yaml --checkpoint runs/charades_i3d/best_model_swa.pth
    python evaluate.py --config configs/charades_i3d.yaml --checkpoint <ckpt> --action-conditional

Frame-mAP: each test video is cut to its first ``num_clips`` (256) feature
vectors, probabilities are sigmoid(0.75 * coarse + 0.25 * fine) with padded
positions set to zero, AP is computed per class over all scored positions, and
the mean is taken over classes with nonzero AP (the PAT implementation).

Action-conditional metrics (Tirupattur et al., CVPR 2021) use PAT's
implementation with threshold 0.5 at tau = 0, 20 and 40 positions.
"""

import argparse
import json

import torch
import yaml

from pam_mamba.apmeter import APMeter
from pam_mamba.data import Charades, collate_fn_unisize
from pam_mamba.model import PAMMamba, combine_logits
from pam_mamba.pat_utils import conditional_metric, get_f1


def load_checkpoint(model, path):
    """Accepts a plain state dict or a torch.optim.swa_utils.AveragedModel state dict."""
    state = torch.load(path, map_location="cpu")
    if any(k.startswith("module.") for k in state):
        state = {k[len("module.") :]: v for k, v in state.items() if k.startswith("module.")}
    model.load_state_dict(state)
    return model


@torch.no_grad()
def predict(model, loader, device):
    """Returns per-video probabilities and labels, cut to the valid positions."""
    model.eval()
    probs_all, labels_all = [], []
    for inputs, mask, labels, _, _ in loader:
        inputs, mask = inputs.to(device), mask.to(device)
        probs = torch.sigmoid(combine_logits(*model(inputs))) * mask.unsqueeze(-1)
        n_valid = int(mask.sum().item())
        probs_all.append(probs[0].cpu().numpy())
        labels_all.append((labels[0].numpy(), n_valid))
    return probs_all, labels_all


def frame_map(probs_all, labels_all):
    apm = APMeter()
    for probs, (labels, _) in zip(probs_all, labels_all, strict=True):
        apm.add(probs, labels)
    ap = 100 * apm.value()
    nonzero = ap[torch.nonzero(ap, as_tuple=False)]
    return nonzero.mean().item()


def action_conditional(probs_all, labels_all):
    preds = [p[:n] for p, (_, n) in zip(probs_all, labels_all, strict=True)]
    gts = [labels[:n] for labels, n in labels_all]
    out = {}
    for tau in (0, 20, 40):
        prec, rec, _, map_ac = conditional_metric(preds, gts, t=tau, thresh=0.5, avg=True)
        out[tau] = {"PAC": 100 * prec, "RAC": 100 * rec, "F1AC": 100 * get_f1(prec, rec), "mAP_AC": 100 * map_ac}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--features")
    p.add_argument("--annotations")
    p.add_argument("--action-conditional", action="store_true")
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    d = cfg["data"]
    features = args.features or d["features"]
    annotations = args.annotations or d["annotations"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = PAMMamba(num_classes=d["num_classes"], **cfg["model"])
    load_checkpoint(model, args.checkpoint).to(device)
    test_set = Charades(annotations, "testing", features, 1, d["num_classes"], d["num_clips"], 0)
    loader = torch.utils.data.DataLoader(
        test_set,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        collate_fn=collate_fn_unisize(d["num_clips"]).charades_collate_fn_unisize,
    )

    probs_all, labels_all = predict(model, loader, device)
    results = {"videos": len(probs_all), "frame_map": frame_map(probs_all, labels_all)}
    print(f"Test videos: {results['videos']}   frame-mAP: {results['frame_map']:.2f}")
    if args.action_conditional:
        results["action_conditional"] = action_conditional(probs_all, labels_all)
        for tau, m in results["action_conditional"].items():
            print(f"tau={tau:2d}  " + "  ".join(f"{k} {v:.1f}" for k, v in m.items()))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
