# PAM-Mamba for Dense Action Detection: How Temporal Coverage Changes Evaluation

[![arXiv](https://img.shields.io/badge/arXiv-2611.00423-b31b1b.svg)](https://arxiv.org/abs/2611.00423)

Official PyTorch implementation of **PAM-Mamba** ([arXiv:2611.00423](https://arxiv.org/abs/2611.00423)).

**Dhruvraj Singh Rawat, Faegheh Sardari, Armin Mustafa**
Centre for Vision, Speech and Signal Processing (CVSSP), University of Surrey

PAM-Mamba is a linear-time (O(T)) model for dense, multi-label action detection on pre-extracted video features. It combines four components:

- **Gated Learnable Positional Encoding (GLPE).** A learnable position table is added through a scalar gate `tanh(g)` that starts at zero.
- **Hub-and-Spoke Funnel.** A full-resolution fine branch feeds coarse branches at strides 2 and 4. Each coarse branch also receives a direct projection of the input (the residual path).
- **Bi-TemBa.** A temporal convolution module followed by a cascaded bidirectional Mamba scan: the backward scan reads the reversed output of the forward scan.
- **Uncertainty-Based Mixup.** After a warm-up, clips are re-paired by the entropy of the model's predictions when their entropies differ by more than a threshold; otherwise pairing is random. As implemented, with batch size 2 (Charades) the re-pairing mixes the two clips when the first one is the more uncertain and leaves both unchanged otherwise. With batch size 1 (MultiTHUMOS, TSU) mixup does nothing.

<p align="center"><img src="assets/architecture.png" width="760" alt="PAM-Mamba architecture"></p>

## Results

Per-frame mAP (%) with the PAT evaluation code. Every token of every test video is scored (consecutive 256-token windows; 2500 on TSU).

| Features | Charades | MultiTHUMOS | TSU | Configs |
|---|---|---|---|---|
| I3D | 26.49 ± 0.20 (26.76) | 44.01 ± 0.27 (44.25) | 35.22 ± 0.81 (35.94) | [`charades_i3d`](configs/charades_i3d.yaml), [`multithumos_i3d`](configs/multithumos_i3d.yaml), [`tsu_i3d`](configs/tsu_i3d.yaml) |
| CLIP | 33.91 ± 0.23 (34.19) | 42.14 ± 0.85 (43.00) | 41.36 ± 0.14 (41.52) | [`charades_clip`](configs/charades_clip.yaml), [`multithumos_clip`](configs/multithumos_clip.yaml), [`tsu_clip`](configs/tsu_clip.yaml) |

The table shows the mean ± sample standard deviation over seeds, with the best seed in brackets (5 seeds on Charades and MultiTHUMOS CLIP, 3 on MultiTHUMOS I3D and TSU). Each run is scored on the test set after every epoch and its best epoch is kept, as the MS-TCT, PAT and MS-Temba training scripts also do, so these scores are selected on the test set. Fixed-epoch scores are in the paper appendix. The TSU learning rate was chosen on held-out training videos (I3D) and held-out training subjects (CLIP), in searches prompted by earlier test results.

Per-epoch logs (`log.csv`) and the resolved config (`summary.json`) of all PAM-Mamba seeds, the TSU runs, the MultiTHUMOS ablations and the PAT CLIP runs are in [`logs/v2`](logs/v2). Older logs, scored on the first 256 tokens of each MultiTHUMOS video, are in [`logs/paper_runs`](logs/paper_runs) and [`logs/ablations`](logs/ablations).

**Model size and compute** for one 256-token window, counted with PyTorch's `FlopCounterMode` on the pure-PyTorch Mamba reference (`pam_mamba/mamba_ref.py`), which sees inside the selective scan. `thop` does not count the fused Mamba kernel and undercounts both.

| Features | Params | GMACs |
|---|---|---|
| I3D | 48.7-48.9 M | 7.7-7.8 |
| CLIP | 45.6-45.8 M | 7.4-7.5 |

The official PAT model measured the same way has 70.4-70.8 M parameters and 8.9-9.0 GMACs in its Charades configuration (3 blocks), and 91.4-91.8 M and 11.6-11.7 GMACs in its MultiTHUMOS configuration (4 blocks).

## Installation

Tested with Python 3.10, PyTorch 2.x and CUDA 12. Mamba needs an NVIDIA GPU.

```bash
git clone https://github.com/dhruvraj-singh-rawat/PAM-Mamba.git
cd PAM-Mamba
conda create -n pam-mamba python=3.10 -y && conda activate pam-mamba
pip install torch --index-url https://download.pytorch.org/whl/cu121   # choose the build for your CUDA
pip install -r requirements.txt
```

## Data

PAM-Mamba trains on pre-extracted features, one `<video_id>.npy` file per video with shape `(T, D)`.

1. **Features** (I3D, D = 1024; CLIP, D = 768) from [thearkaprava/Temporal_Action_Detection](https://huggingface.co/datasets/thearkaprava/Temporal_Action_Detection):

   ```bash
   huggingface-cli download thearkaprava/Temporal_Action_Detection --repo-type dataset \
       --local-dir data/Temporal_Action_Detection \
       --include "charades_features_i3d/*" "charades_features_clip/*" "multithumos_features/*"
   ```

2. **Annotations.** Charades from [PAT](https://github.com/faeghehsardari/PAT-ICCVW) and MultiTHUMOS from [MS-Temba](https://github.com/thearkaprava/MS-Temba):

   ```bash
   curl -L -o data/charades.json https://raw.githubusercontent.com/faeghehsardari/PAT-ICCVW/main/data/charades.json
   curl -L -o data/multithumos.json https://raw.githubusercontent.com/thearkaprava/MS-Temba/main/data/multithumos.json
   ```

The configs expect this layout:

```
data/
├── charades.json
├── multithumos.json
└── Temporal_Action_Detection/
    ├── charades_features_i3d/
    ├── charades_features_clip/
    └── multithumos_features/
        ├── multithumos_features_i3d/
        └── multithumos_features_clip/
```

To use other locations, pass `--features` and `--annotations`.

## Training

```bash
python train.py --config configs/charades_i3d.yaml
python train.py --config configs/charades_clip.yaml
python train.py --config configs/multithumos_i3d.yaml
python train.py --config configs/multithumos_clip.yaml
python train.py --config configs/tsu_i3d.yaml
python train.py --config configs/tsu_clip.yaml
```

Add `--wandb` to log to Weights & Biases. Checkpoints and a `log.csv` are written to `runs/<config name>/`.

The training loop is the one used for the paper:

- AdamW with StepLR, gradient clipping at 1.0, and Asymmetric Loss on both heads (weights 0.75 coarse, 0.25 fine).
- SWA starts at the configured epoch and then replaces StepLR.
- After every epoch the base model, and the SWA model once SWA has started, are scored on the test split. The reported score is the best of these evaluations.
- The default seed is 42 (the paper's other seeds: `--set training.seed=1` to `4`), and cuDNN runs in deterministic mode. The Mamba CUDA kernels are not bitwise deterministic, so reruns can differ by a few tenths of a point.

### Ablations

Each variant removes one component from the CLIP configuration:

```bash
python train.py --config configs/charades_clip.yaml --ablation B      # A ... G
python train.py --config configs/multithumos_clip.yaml --ablation B
```

| Variant | Removed component | Charades | MultiTHUMOS |
|---|---|---|---|
| A | none (full model) | 33.70 | 43.00 |
| B | Gated PE | 34.15 | 40.59 |
| C | multi-scale (fine branch only) | 33.29 | 42.30 |
| D | residual paths | 34.63 | 41.93 |
| E | backward Mamba scan | 33.45 | 41.83 |
| F | uncertainty mixup (random mixup only) | 33.81 | 42.45 |
| G | SWA | 32.63 | 41.57 |

MultiTHUMOS is scored on every token. The Charades ablations are an earlier, separate series whose full model scores 33.70. Each ablation is a single run; the MultiTHUMOS CLIP seed standard deviation is 0.85, so most differences are within run-to-run variation. Variant B also removes the 0.1 dropout inside the GLPE module, so its drop cannot be assigned to the positional signal alone. On MultiTHUMOS the batch size is 1, so mixup does nothing; the difference for variant F there reflects run-to-run variation.

## Evaluation

```bash
python evaluate.py --config configs/charades_i3d.yaml --checkpoint runs/charades_i3d/best_model_swa.pth
python evaluate.py --config configs/charades_i3d.yaml --checkpoint <ckpt> --action-conditional
python evaluate.py --config configs/charades_i3d.yaml --checkpoint <ckpt> --save-preds preds.pkl
```

`--save-preds` writes `{video_id: probabilities (num_classes, T)}` for every test video, so the predictions can be rescored with other evaluation code (for example detection or segmentation mAP).

The evaluation follows PAT's implementation exactly:

- With `data.test_full_video: true` (the MultiTHUMOS and TSU configs) or `--full-video`, each test video is scored in full as consecutive `num_clips`-token windows (256; 2500 on TSU), the last one zero-padded, exactly as `train.py` scores it. `--stride` below `num_clips` averages overlapping windows instead. Otherwise each test video is cut to its first 256 feature positions .
- Probabilities are `sigmoid(0.75 · coarse + 0.25 · fine)`, with padded positions set to zero.
- AP is computed per class over all positions, and the classes with nonzero AP are averaged.

All Charades test videos fit in 256 positions, so both protocols agree there. Most MultiTHUMOS test videos are longer.

`--action-conditional` adds the metrics of Tirupattur et al. (CVPR 2021) at τ = 0, 20 and 40, using PAT's implementation. The paper values (F1AC 28.0 / 31.8 / 31.7, mAP_AC 30.3 / 36.7 / 35.6) come from the best Charades I3D run. An earlier run's log is in [`logs/action_conditional`](logs/action_conditional/charades_i3d).

## Repository structure

```
pam_mamba/
  model.py       PAM-Mamba: GLPE, Hub-and-Spoke encoder, Bi-TemBa, SimpleFuser
  mixup.py       Uncertainty-Based Mixup
  data.py        feature dataset and collate function (from PAT)
  apmeter.py     per-class average precision
  pat_utils.py   Asymmetric Loss and action-conditional metrics (from PAT)
configs/         hyper-parameters of the paper runs
logs/            training logs of the paper and ablation runs
tools/           parameter and FLOP counting
train.py         training (and ablations)
evaluate.py      evaluation
```

## Citation

```bibtex
@article{rawat2026pammamba,
  title   = {{PAM-Mamba} for Dense Action Detection: How Temporal Coverage Changes Evaluation},
  author  = {Rawat, Dhruvraj Singh and Sardari, Faegheh and Mustafa, Armin},
  journal = {arXiv preprint arXiv:2611.00423},
  year    = {2026}
}
```

## Acknowledgements

This code builds on [PAT](https://github.com/faeghehsardari/PAT-ICCVW): the data loader, AP meter, Asymmetric Loss and action-conditional metrics come from it. It also uses [Mamba](https://github.com/state-spaces/mamba), [MS-Temba](https://github.com/thearkaprava/MS-Temba), and the features released at [thearkaprava/Temporal_Action_Detection](https://huggingface.co/datasets/thearkaprava/Temporal_Action_Detection).
