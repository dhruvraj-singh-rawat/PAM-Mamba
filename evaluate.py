"""Evaluate a PAM-Mamba checkpoint with the PAT evaluation protocol.

    python evaluate.py --config configs/charades_i3d.yaml --checkpoint runs/charades_i3d/best_model_swa.pth
    python evaluate.py --config configs/charades_i3d.yaml --checkpoint <ckpt> --action-conditional
    python evaluate.py --config configs/charades_i3d.yaml --checkpoint <ckpt> --save-preds preds.pkl

Frame-mAP: with --full-video (or ``data.test_full_video: true`` in the config, the
default for MultiTHUMOS and TSU) every test video is scored in full, as consecutive
``num_clips``-token windows with the last one zero-padded (the protocol train.py logs);
--stride < num_clips averages overlapping windows instead. Without it, each test video
is cut to its first ``num_clips`` feature vectors. Probabilities are sigmoid(0.75 * coarse + 0.25 * fine) with padded
positions set to zero, AP is computed per class over all scored positions, and
the mean is taken over classes with nonzero AP (the PAT implementation).

Action-conditional metrics (Tirupattur et al., CVPR 2021) use PAT's
implementation with threshold 0.5 at tau = 0, 20 and 40 positions.

--save-preds writes a pickle {video_id: probabilities (num_classes, T_valid)},
float32, one entry per test video (the format used by other benchmarks'
scoring scripts, e.g. to rescore PAM-Mamba with detection metrics).
"""

import argparse
import json
import pickle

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
    """Returns per-video probabilities (padded positions zeroed), (labels, number of valid positions) and video ids."""
    model.eval()
    probs_all, labels_all, video_ids = [], [], []
    for inputs, mask, labels, meta, _ in loader:
        inputs, mask = inputs.to(device), mask.to(device)
        probs = torch.sigmoid(combine_logits(*model(inputs))) * mask.unsqueeze(-1)
        n_valid = int(mask.sum().item())
        probs_all.append(probs[0].cpu().numpy())
        labels_all.append((labels[0].numpy(), n_valid))
        video_ids.append(meta[0][0])
    return probs_all, labels_all, video_ids


@torch.no_grad()
def predict_full_video(model, dataset, device, num_clips, stride):
    """Whole-video prediction with windows of num_clips tokens every `stride` tokens.
    stride == num_clips gives consecutive windows (PAT protocol); a smaller stride
    averages the overlapping window predictions."""
    model.eval()
    probs_all, labels_all, video_ids = [], [], []
    for i in range(len(dataset)):
        features, labels, _, _, meta = dataset[i]
        n = features.shape[0]
        x = torch.from_numpy(features).to(device).permute(3, 0, 1, 2)  # (C, n, 1, 1)
        if stride == num_clips:  # consecutive windows, last one zero-padded (same as train.py's full-video collate)
            starts = list(range(0, n, num_clips))
        else:  # overlapping windows; a final window ending at n covers the tail
            starts = list(range(0, max(n - num_clips, 0) + 1, stride))
            if starts[-1] + num_clips < n:
                starts.append(n - num_clips)
        acc = torch.zeros(n, labels.shape[1], device=device)
        cnt = torch.zeros(n, 1, device=device)
        for s in starts:
            w = x[:, s : s + num_clips]
            t = w.shape[1]
            if t < num_clips:  # short video: zero-pad like the training collate
                w = torch.cat([w, w.new_zeros(w.shape[0], num_clips - t, 1, 1)], dim=1)
            p = torch.sigmoid(combine_logits(*model(w.unsqueeze(0))))[0, :t]
            acc[s : s + t] += p
            cnt[s : s + t] += 1
        probs_all.append((acc / cnt).cpu().numpy())
        labels_all.append((labels[:n], n))
        video_ids.append(meta[0])
    return probs_all, labels_all, video_ids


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
    p.add_argument("--full-video", action="store_true", help="score whole test videos in num_clips windows")
    p.add_argument("--stride", type=int, help="window stride for --full-video (default num_clips: no overlap)")
    p.add_argument("--save-preds", metavar="PATH", help="write {video_id: probs (num_classes, T_valid)} to a pickle")
    args = p.parse_args()
    if args.stride is not None and args.stride < 1:
        p.error("--stride must be >= 1")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    d = cfg["data"]
    features = args.features or d["features"]
    annotations = args.annotations or d["annotations"]
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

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

    if args.stride is not None and args.stride > d["num_clips"]:
        raise SystemExit(f"--stride must be <= num_clips ({d['num_clips']}); larger strides leave tokens unscored")
    if args.full_video or d.get("test_full_video", False):
        full_set = Charades(annotations, "testing", features, 1, d["num_classes"], d["num_clips"], 0, full_video=True)
        probs_all, labels_all, video_ids = predict_full_video(
            model, full_set, device, d["num_clips"], args.stride or d["num_clips"]
        )
    else:
        probs_all, labels_all, video_ids = predict(model, loader, device)
    results = {"videos": len(probs_all), "frame_map": frame_map(probs_all, labels_all)}
    print(f"Test videos: {results['videos']}   frame-mAP: {results['frame_map']:.2f}")
    if args.action_conditional:
        results["action_conditional"] = action_conditional(probs_all, labels_all)
        for tau, m in results["action_conditional"].items():
            print(f"tau={tau:2d}  " + "  ".join(f"{k} {v:.1f}" for k, v in m.items()))
    if args.save_preds:
        preds = {v: p[:n].T.astype("float32") for v, p, (_, n) in zip(video_ids, probs_all, labels_all, strict=True)}
        with open(args.save_preds, "wb") as f:
            pickle.dump(preds, f)
        print(f"Saved predictions for {len(preds)} videos to {args.save_preds}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
