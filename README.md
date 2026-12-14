# PAM-Mamba: Efficient Dense Action Detection using Mamba

[![arXiv](https://img.shields.io/badge/arXiv-2611.00423-b31b1b.svg)](https://arxiv.org/abs/2611.00423)

Official PyTorch implementation of **PAM-Mamba** ([arXiv:2611.00423](https://arxiv.org/abs/2611.00423)).

**Dhruvraj Singh Rawat, Faegheh Sardari, Armin Mustafa**
Centre for Vision, Speech and Signal Processing (CVSSP), University of Surrey

PAM-Mamba is a linear-time (O(T)) model for dense, multi-label action detection on pre-extracted video features. It combines four components:

- **Gated Learnable Positional Encoding (GLPE).** A learnable position table is added through a scalar gate `tanh(g)` that starts at zero.
- **Hub-and-Spoke Funnel.** A full-resolution fine branch feeds coarse branches at strides 2 and 4. Each coarse branch also receives a direct projection of the input (the residual path).
- **Bi-TemBa.** A temporal convolution module followed by a cascaded bidirectional Mamba scan: the backward scan reads the reversed output of the forward scan.
- **Uncertainty-Based Mixup.** After a warm-up, the clips the model is least sure about are mixed with the clips it is most sure about.

<p align="center"><img src="assets/architecture.png" width="760" alt="PAM-Mamba architecture"></p>

## Results

Per-frame mAP (%) with the PAT evaluation protocol. The test split is used as in PAT.

| Features | Charades | MultiTHUMOS | Config |
|---|---|---|---|
| I3D | **26.82** | **46.56** | [`charades_i3d`](configs/charades_i3d.yaml), [`multithumos_i3d`](configs/multithumos_i3d.yaml) |
| CLIP | **34.59** | **46.92** | [`charades_clip`](configs/charades_clip.yaml), [`multithumos_clip`](configs/multithumos_clip.yaml) |

The per-epoch training logs of these four runs are in [`logs/paper_runs`](logs/paper_runs). The logs of the 14 ablation runs in Table 2 are in [`logs/ablations`](logs/ablations).

**Model size and compute**, counted with [`thop`](https://github.com/Lyken17/pytorch-OpCounter) on a 256-position input (`python tools/count_params.py --config <config>`):

| Features | Params | GFLOPs |
|---|---|---|
| I3D | 27.9 M | 4.78 |
| CLIP | 26.1 M | 4.48 |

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
```

Add `--wandb` to log to Weights & Biases. Checkpoints and a `log.csv` are written to `runs/<config name>/`.

The training loop is the one used for the paper:

- AdamW with StepLR, gradient clipping at 1.0, and Asymmetric Loss on both heads (weights 0.75 coarse, 0.25 fine).
- SWA starts at the configured epoch and then replaces StepLR.
- After every epoch the base model, and the SWA model once SWA has started, are scored on the test split. The reported score is the best of these evaluations.
- Seeds are fixed at 42 and cuDNN runs in deterministic mode. The Mamba CUDA kernels are not bitwise deterministic, so reruns can differ by a few tenths of a point.

### Ablations (Table 2)

Each variant removes one component from the CLIP configuration:

```bash
python train.py --config configs/charades_clip.yaml --ablation B      # A ... G
python train.py --config configs/multithumos_clip.yaml --ablation B
```

| Variant | Removed component | Charades | MultiTHUMOS |
|---|---|---|---|
| A | none (full model) | 33.70 | 46.13 |
| B | Gated PE | 34.15 | 45.37 |
| C | multi-scale (fine branch only) | 33.29 | 45.67 |
| D | residual paths | 34.63 | 44.99 |
| E | backward Mamba scan | 33.45 | 44.87 |
| F | uncertainty mixup (random mixup only) | 33.81 | 45.25 |
| G | SWA | 32.63 | 44.72 |

The ablation runs are a separate series from the main results, so their full model scores 33.70 on Charades rather than 34.59. On MultiTHUMOS the batch size is 1, so mixup does nothing; the difference for variant F there reflects run-to-run variation.

## Evaluation

```bash
python evaluate.py --config configs/charades_i3d.yaml --checkpoint runs/charades_i3d/best_model_swa.pth
python evaluate.py --config configs/charades_i3d.yaml --checkpoint <ckpt> --action-conditional
python evaluate.py --config configs/charades_i3d.yaml --checkpoint <ckpt> --save-preds preds.pkl
```

`--save-preds` writes `{video_id: probabilities (num_classes, T)}` for every test video, so the predictions can be rescored with other evaluation code (for example detection or segmentation mAP).

The evaluation follows PAT's implementation exactly:

- Each test video is cut to its first 256 feature positions.
- Probabilities are `sigmoid(0.75 · coarse + 0.25 · fine)`, with padded positions set to zero.
- AP is computed per class over all positions, and the classes with nonzero AP are averaged.

All Charades test videos fit in 256 positions. Most MultiTHUMOS test videos are longer, so only their first 256 positions are scored.

`--action-conditional` adds the metrics of Tirupattur et al. (CVPR 2021) at τ = 0, 20 and 40, using PAT's implementation. The paper's values (F1AC 27.9 / 31.8 / 31.6, mAP_AC 30.1 / 36.4 / 35.4) were computed in a separate run of the Charades I3D configuration; its log is in [`logs/action_conditional`](logs/action_conditional/charades_i3d).

## Repository structure

```
pam_mamba/
  model.py       PAM-Mamba: GLPE, Hub-and-Spoke encoder, Bi-TemBa, SimpleFuser
  mixup.py       Uncertainty-Based Mixup
  data.py        feature dataset and collate function (from PAT)
  apmeter.py     per-class average precision
  pat_utils.py   Asymmetric Loss and action-conditional metrics (from PAT)
configs/         hyper-parameters of the four paper runs
logs/            training logs of the paper and ablation runs
tools/           parameter and FLOP counting
train.py         training (and ablations)
evaluate.py      evaluation
```

## Citation

```bibtex
@article{rawat2026pammamba,
  title   = {{PAM-Mamba}: Efficient Dense Action Detection using Mamba},
  author  = {Rawat, Dhruvraj Singh and Sardari, Faegheh and Mustafa, Armin},
  journal = {arXiv preprint arXiv:2611.00423},
  year    = {2026}
}
```

## Acknowledgements

This code builds on [PAT](https://github.com/faeghehsardari/PAT-ICCVW): the data loader, AP meter, Asymmetric Loss and action-conditional metrics come from it. It also uses [Mamba](https://github.com/state-spaces/mamba), [MS-Temba](https://github.com/thearkaprava/MS-Temba), and the features released at [thearkaprava/Temporal_Action_Detection](https://huggingface.co/datasets/thearkaprava/Temporal_Action_Detection).
