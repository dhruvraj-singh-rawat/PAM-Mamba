"""Train PAM-Mamba on pre-extracted Charades or MultiTHUMOS features.

Examples
--------
    python train.py --config configs/charades_i3d.yaml
    python train.py --config configs/multithumos_clip.yaml --wandb
    python train.py --config configs/charades_clip.yaml --ablation D   # w/o residual paths

The test split is scored after every epoch with the PAT frame-mAP protocol
(see ``evaluate.py``). Once SWA starts, the averaged model is scored too, and the
best score so far is the maximum over both, as in the paper.
"""

import argparse
import csv
import json
import math
import os
import random

import numpy as np
import torch
import yaml
from torch.optim.swa_utils import SWALR, AveragedModel

from pam_mamba.apmeter import APMeter
from pam_mamba.data import Charades, collate_fn_unisize
from pam_mamba.mixup import random_mixup, uncertainty_mixup
from pam_mamba.model import COARSE_WEIGHT, FINE_WEIGHT, PAMMamba, combine_logits
from pam_mamba.pat_utils import AsymmetricLoss

# Component ablations of Table 2: each variant removes one component.
ABLATIONS = {
    "A": ("Full model", {}, {}),
    "B": ("w/o Gated PE", {"use_gated_pe": False}, {}),
    "C": ("w/o Multi-Scale", {"use_coarse_branches": False}, {}),
    "D": ("w/o Residual Paths", {"use_residual_paths": False}, {}),
    "E": ("w/o Bi-TemBa (forward scan only)", {"bidirectional": False}, {}),
    "F": ("w/o Uncertainty Mixup (random mixup only)", {}, {"uncertainty_mixup": False}),
    "G": ("w/o SWA", {}, {"swa": False}),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="YAML file in configs/")
    p.add_argument("--features", help="override data.features (folder of <video_id>.npy files)")
    p.add_argument("--annotations", help="override data.annotations (JSON file)")
    p.add_argument("--output", default=None, help="output folder (default: runs/<config name>)")
    p.add_argument("--ablation", choices=sorted(ABLATIONS), help="train an ablation variant of Table 2")
    p.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    p.add_argument("--num-workers", type=int, default=8)
    return p.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_loaders(cfg, device, num_workers):
    d = cfg["data"]
    collate = collate_fn_unisize(d["num_clips"]).charades_collate_fn_unisize
    pin = device.type == "cuda"
    train_set = Charades(
        d["annotations"], "training", d["features"], cfg["training"]["batch_size"], d["num_classes"], d["num_clips"], 0
    )
    test_set = Charades(d["annotations"], "testing", d["features"], 1, d["num_classes"], d["num_clips"], 0)
    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
        collate_fn=collate,
    )
    test_loader = torch.utils.data.DataLoader(
        test_set, batch_size=1, shuffle=False, num_workers=min(2, num_workers), pin_memory=pin, collate_fn=collate
    )
    return train_loader, test_loader


def forward_loss(model, criterion, inputs, mask, labels):
    """Weighted ASL on both heads, normalised by the number of valid positions."""
    coarse_logits, fine_logits = model(inputs)
    n_valid = torch.sum(mask)
    loss = (
        COARSE_WEIGHT * criterion(coarse_logits, labels) / n_valid
        + FINE_WEIGHT * criterion(fine_logits, labels) / n_valid
    )
    return combine_logits(coarse_logits, fine_logits), loss


def train_one_epoch(model, criterion, optimizer, loader, epoch, cfg, device, use_unc_mixup, skip_nonfinite):
    model.train()
    mix = cfg["training"]["mixup"]
    apm, total_loss, n_iter = APMeter(), 0.0, 0
    for inputs, mask, labels, _, _ in loader:
        optimizer.zero_grad()
        n_iter += 1
        inputs, mask, labels = inputs.to(device), mask.to(device), labels.to(device)
        if mix["enable"]:
            if use_unc_mixup and epoch >= mix["transition_epoch"]:
                inputs, labels = uncertainty_mixup(inputs, labels, model, mix["alpha"], mix["uncertainty_threshold"])
            else:
                inputs, labels = random_mixup(inputs, labels, mix["alpha"])
        logits, loss = forward_loss(model, criterion, inputs, mask, labels)
        if skip_nonfinite and not math.isfinite(loss.item()):
            continue
        apm.add(torch.sigmoid(logits).detach().cpu().numpy()[0], labels.detach().cpu().numpy()[0])
        total_loss += loss.item()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip"])
        if skip_nonfinite and not math.isfinite(grad_norm.item()):
            optimizer.zero_grad()
            continue
        optimizer.step()
    return 100 * apm.value().mean().item(), total_loss / max(n_iter, 1)


@torch.no_grad()
def evaluate_frame_map(model, criterion, loader, device):
    """PAT protocol: sigmoid of the combined logits, padded positions zeroed,
    per-class AP over all scored positions, mean over classes with nonzero AP."""
    model.eval()
    apm, total_loss, n_iter = APMeter(), 0.0, 0
    for inputs, mask, labels, _, _ in loader:
        n_iter += 1
        inputs, mask, labels = inputs.to(device), mask.to(device), labels.to(device)
        logits, loss = forward_loss(model, criterion, inputs, mask, labels)
        probs = torch.sigmoid(logits) * mask.unsqueeze(-1)
        # PAT's AsymmetricLoss switches autograd back on internally, hence detach().
        apm.add(probs.detach().cpu().numpy()[0], labels.cpu().numpy()[0])
        total_loss += loss.item()
    ap = 100 * apm.value()
    nonzero = ap[torch.nonzero(ap, as_tuple=False)]
    return (nonzero.mean().item() if nonzero.numel() else 0.0), total_loss / max(n_iter, 1)


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.features:
        cfg["data"]["features"] = args.features
    if args.annotations:
        cfg["data"]["annotations"] = args.annotations

    run_name = os.path.splitext(os.path.basename(args.config))[0]
    model_flags, train_flags = {}, {}
    if args.ablation:
        label, model_flags, train_flags = ABLATIONS[args.ablation]
        run_name += f"_ablation_{args.ablation}"
        print(f"Ablation {args.ablation}: {label}")
    out_dir = args.output or os.path.join("runs", run_name)
    os.makedirs(out_dir, exist_ok=True)

    tcfg = cfg["training"]
    set_seed(tcfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    criterion = AsymmetricLoss(
        gamma_pos=cfg["loss"]["gamma_pos"], gamma_neg=cfg["loss"]["gamma_neg"], clip=cfg["loss"]["clip"]
    )
    train_loader, test_loader = build_loaders(cfg, device, args.num_workers)

    model = PAMMamba(num_classes=cfg["data"]["num_classes"], **cfg["model"], **model_flags).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["learning_rate"], weight_decay=tcfg["weight_decay"])
    lr_sched = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=tcfg["scheduler"]["step_size"], gamma=tcfg["scheduler"]["gamma"]
    )
    swa_enabled = tcfg["swa"]["enable"] and train_flags.get("swa", True)
    swa_start = tcfg["swa"]["start_epoch"]
    swa_model = AveragedModel(model)
    swa_sched = SWALR(optimizer, swa_lr=tcfg["swa"]["lr"])
    use_unc_mixup = tcfg["mixup"]["uncertainty"] and train_flags.get("uncertainty_mixup", True)
    skip_nonfinite = args.ablation is not None  # the ablation runs skipped non-finite batches

    wandb_run = None
    if args.wandb:
        import wandb

        wandb_run = wandb.init(project="pam-mamba", name=run_name, config=cfg)

    log_path = os.path.join(out_dir, "log.csv")
    fields = ["epoch", "train_map", "train_loss", "test_map", "test_loss", "swa_test_map", "best_map", "lr"]
    with open(log_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()

    best_map, patience = 0.0, 0
    for epoch in range(tcfg["num_epochs"]):
        train_map, train_loss = train_one_epoch(
            model, criterion, optimizer, train_loader, epoch, cfg, device, use_unc_mixup, skip_nonfinite
        )
        swa_active = swa_enabled and epoch >= swa_start
        if swa_active:
            swa_model.update_parameters(model)
            swa_sched.step()
        else:
            lr_sched.step()

        test_map, test_loss = evaluate_frame_map(model, criterion, test_loader, device)
        swa_map = evaluate_frame_map(swa_model, criterion, test_loader, device)[0] if swa_active else None
        score = max(test_map, swa_map) if swa_active else test_map

        if score > best_map:
            best_map, patience = score, 0
            torch.save(model.state_dict(), os.path.join(out_dir, "best_model_base.pth"))
            if swa_active:
                torch.save(swa_model.state_dict(), os.path.join(out_dir, "best_model_swa.pth"))
        else:
            patience += 1

        row = {
            "epoch": epoch,
            "train_map": train_map,
            "train_loss": train_loss,
            "test_map": test_map,
            "test_loss": test_loss,
            "swa_test_map": swa_map,
            "best_map": best_map,
            "lr": optimizer.param_groups[0]["lr"],
        }
        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(row)
        if wandb_run:
            wandb_run.log({k: v for k, v in row.items() if v is not None})
        swa_text = f"  swa {swa_map:.2f}" if swa_map is not None else ""
        print(f"epoch {epoch:3d}  train {train_map:.2f}  test {test_map:.2f}{swa_text}  best {best_map:.2f}")

        if patience >= tcfg["patience"]:
            print(f"Early stopping at epoch {epoch}.")
            break

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({"config": args.config, "ablation": args.ablation, "best_frame_map": best_map}, f, indent=2)
    print(f"Best frame-mAP: {best_map:.2f}")
    if wandb_run:
        wandb_run.finish()


if __name__ == "__main__":
    main()
