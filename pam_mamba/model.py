"""PAM-Mamba: efficient dense action detection with Mamba.

The model takes a clip of pre-extracted features (one vector per temporal
position) and predicts per-position probabilities for every action class:

1. Gated Learnable Positional Encoding (GLPE), Sec. 3.2 of the paper.
2. Hub-and-Spoke Funnel: a full-resolution fine branch plus coarse branches at
   strides 2 and 4, each fed by the fine branch (hub path) and by a direct
   projection of the input (residual path), Sec. 3.3.
3. Bi-TemBa blocks: a temporal convolution module followed by a cascaded
   forward/backward Mamba scan, Sec. 3.4.
4. SimpleFuser: per-branch projections, a softmax-weighted sum of the upsampled
   coarse branches, and separate coarse and fine classification heads.

The ``use_*`` / ``bidirectional`` switches exist only for the ablations in
Table 2; the paper model uses the defaults.
"""

from functools import partial

import torch
import torch.utils.checkpoint
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import DropPath, trunc_normal_

try:
    from mamba_ssm.modules.mamba_simple import Mamba
except ImportError as _err:  # no CUDA build: fall back to the pure-PyTorch reference (same parameters, slower)
    import warnings

    warnings.warn(
        f"mamba_ssm not available ({_err}); using the slow pure-PyTorch Mamba reference. "
        "On a CUDA machine this usually means a broken mamba-ssm/causal-conv1d install.",
        stacklevel=2,
    )
    from .mamba_ref import Mamba

COARSE_WEIGHT = 0.75  # weight of the coarse head in the loss and at inference
FINE_WEIGHT = 0.25  # weight of the fine head


class GatedLearnablePositionalEncoding(nn.Module):
    """x' = x + tanh(g) * P[:T], with the gate g initialised to 0."""

    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, d_model))
        trunc_normal_(self.pos_embed, std=0.02)
        self.pos_gate = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        gated_pos = torch.tanh(self.pos_gate) * self.pos_embed[:, : x.size(1), :]
        return self.dropout(x + gated_pos)


class MambaBlock(nn.Module):
    """Pre-norm Mamba layer: LayerNorm then the Mamba mixer."""

    def __init__(self, dim, mixer_cls, norm_cls=nn.LayerNorm, drop_path=0.0):
        super().__init__()
        self.mixer = mixer_cls(dim)
        self.norm = norm_cls(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, hidden_states, residual=None):
        if residual is None:
            residual = hidden_states
        else:
            residual = residual + self.drop_path(hidden_states)
        hidden_states = self.norm(residual.to(dtype=self.norm.weight.dtype))
        return self.mixer(hidden_states), residual


def create_block(d_model, d_state=16, norm_epsilon=1e-5, layer_idx=None, drop_path=0.0):
    mixer_cls = partial(Mamba, d_state=d_state, layer_idx=layer_idx)
    norm_cls = partial(nn.LayerNorm, eps=norm_epsilon)
    return MambaBlock(d_model, mixer_cls, norm_cls=norm_cls, drop_path=drop_path)


class BidirectionalMamba(nn.Module):
    """Cascaded bidirectional scan.

    The backward layer reads the time-reversed *output of the forward layer*,
    not the reversed input; the two directions are summed and normalised.
    """

    def __init__(self, embed_dim, depth=1, d_state=16, drop_path_rate=0.0, bidirectional=True):
        super().__init__()
        self.bidirectional = bidirectional
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth * 2)]
        self.layers = nn.ModuleList(
            create_block(embed_dim, d_state=d_state, layer_idx=i, drop_path=dpr[i]) for i in range(depth * 2)
        )
        self.norm_f = nn.LayerNorm(embed_dim)

    def forward(self, x):
        residual = None
        for i in range(len(self.layers) // 2):
            fwd_layer, bwd_layer = self.layers[2 * i], self.layers[2 * i + 1]
            h_fwd, residual_fwd = fwd_layer(x, residual)
            if self.bidirectional:
                h_bwd, _ = bwd_layer(h_fwd.clone().flip([1]), None)
                x = h_fwd + h_bwd.flip([1])
            else:
                x = h_fwd
            residual = residual_fwd
        return self.norm_f(x)


class TemporalConvModule(nn.Module):
    """TCM: Conv1d (kernel 3) -> LayerNorm -> GELU."""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dilation=1):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=dilation * (kernel_size - 1) // 2,
            dilation=dilation,
        )
        self.norm = nn.LayerNorm(out_channels)
        self.activation = nn.GELU()

    def forward(self, x):  # (B, T, C)
        return self.activation(self.norm(self.conv(x.transpose(1, 2)).transpose(1, 2)))


class BiTemBa(nn.Module):
    """Bi-TemBa block: x + BidirectionalMamba(TCM(x))."""

    def __init__(self, channels, mamba_depth=1, d_state=16, drop_path_rate=0.0, bidirectional=True):
        super().__init__()
        self.tcm = TemporalConvModule(channels, channels)
        self.d_ssm = BidirectionalMamba(
            channels,
            depth=mamba_depth,
            d_state=d_state,
            drop_path_rate=drop_path_rate,
            bidirectional=bidirectional,
        )

    def forward(self, x):
        return x + self.d_ssm(self.tcm(x))


class TemporalMergingBlock(nn.Module):
    """Strided Conv1d (kernel 3, padding 1) followed by LayerNorm."""

    def __init__(self, in_chans, embed_dim, stride=1):
        super().__init__()
        self.proj = nn.Conv1d(in_chans, embed_dim, kernel_size=3, stride=stride, padding=1)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):  # (B, T, C_in) -> (B, T / stride, C_out)
        return self.norm(self.proj(x.transpose(1, 2)).transpose(1, 2))


class HubAndSpokeEncoder(nn.Module):
    """Fine branch at stride 1 and coarse branches at strides 2, 4, ....

    Coarse branch s receives phi_hub(x_fine) + phi_res(x'): the downsampled fine
    features plus a direct projection of the (position-encoded) input.
    """

    def __init__(
        self,
        in_feat_dim,
        embed_dims,
        mamba_depth,
        d_state,
        drop_path_rate,
        use_coarse_branches=True,
        use_residual_paths=True,
        bidirectional=True,
    ):
        super().__init__()
        self.num_branches = len(embed_dims)
        self.use_coarse_branches = use_coarse_branches
        self.use_residual_paths = use_residual_paths
        # Recompute BiTemBa activations in the backward pass (same gradients, less memory, ~30% slower).
        self.grad_checkpoint = False
        temba = partial(
            BiTemBa,
            mamba_depth=mamba_depth,
            d_state=d_state,
            drop_path_rate=drop_path_rate,
            bidirectional=bidirectional,
        )

        self.merging_block_fine = TemporalMergingBlock(in_feat_dim, embed_dims[0])
        self.temba_block_fine = temba(embed_dims[0])
        self.norm_fine = nn.LayerNorm(embed_dims[0])

        if use_coarse_branches:
            self.coarse_merging_blocks = nn.ModuleList()
            self.residual_merging_blocks = nn.ModuleList()
            self.coarse_temba_blocks = nn.ModuleList()
            self.coarse_norms = nn.ModuleList()
            for i in range(1, self.num_branches):
                stride = 2**i
                self.coarse_merging_blocks.append(TemporalMergingBlock(embed_dims[0], embed_dims[i], stride=stride))
                self.residual_merging_blocks.append(TemporalMergingBlock(in_feat_dim, embed_dims[i], stride=stride))
                self.coarse_temba_blocks.append(temba(embed_dims[i]))
                self.coarse_norms.append(nn.LayerNorm(embed_dims[i]))

    def _temba(self, block, x):
        if self.grad_checkpoint and self.training and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
        return block(x)

    def forward(self, x):
        x_fine = self.norm_fine(self._temba(self.temba_block_fine, self.merging_block_fine(x)))
        outs = [x_fine]
        if not self.use_coarse_branches:
            return outs
        for i in range(self.num_branches - 1):
            coarse_input = self.coarse_merging_blocks[i](x_fine)
            if self.use_residual_paths:
                coarse_input = coarse_input + self.residual_merging_blocks[i](x)
            outs.append(self.coarse_norms[i](self._temba(self.coarse_temba_blocks[i], coarse_input)))
        return outs


class SimpleFuser(nn.Module):
    """Projects each branch to a common width, fuses the coarse branches with
    softmax-normalised scalar weights after linear upsampling, and applies
    separate coarse and fine heads."""

    def __init__(self, in_channels_list, out_channels, num_classes):
        super().__init__()
        self.num_coarse_branches = len(in_channels_list) - 1
        self.projections = nn.ModuleList(nn.Linear(d, out_channels) for d in in_channels_list)
        if self.num_coarse_branches > 0:
            self.fusion_weights = nn.Parameter(torch.ones(self.num_coarse_branches))
        self.head_coarse = nn.Linear(out_channels, num_classes)
        self.head_fine = nn.Linear(out_channels, num_classes)

    def forward(self, features_list):
        fine = self.projections[0](features_list[0])
        if self.num_coarse_branches == 0:  # single-scale ablation: both heads read the fine branch
            return self.head_coarse(fine), self.head_fine(fine)
        target_size = fine.shape[1]
        coarse_list = []
        for i, feat in enumerate(features_list[1:], 1):
            proj = self.projections[i](feat).transpose(1, 2)
            proj = F.interpolate(proj, size=target_size, mode="linear", align_corners=False)
            coarse_list.append(proj.transpose(1, 2))
        weights = F.softmax(self.fusion_weights, dim=0)
        coarse = sum(coarse_list[i] * weights[i] for i in range(self.num_coarse_branches))
        return self.head_coarse(coarse), self.head_fine(fine)


class PAMMamba(nn.Module):
    """PAM-Mamba.

    Input: features of shape (B, C_in, T, 1, 1), as produced by the data loader.
    Output: (coarse_logits, fine_logits), each of shape (B, T, num_classes).
    Use :func:`combine_logits` for the final per-position logits.
    """

    def __init__(
        self,
        in_feat_dim,
        num_classes,
        inter_channels=(1024, 768, 512),
        final_embedding_dim=1024,
        encoder_mamba_depth=1,
        d_state=18,
        drop_path_rate=0.3,
        use_gated_pe=True,
        use_coarse_branches=True,
        use_residual_paths=True,
        bidirectional=True,
        **_,
    ):
        super().__init__()
        inter_channels = list(inter_channels)
        self.use_gated_pe = use_gated_pe
        self.dropout = nn.Dropout(p=0.5)
        if use_gated_pe:
            self.pos_embed = GatedLearnablePositionalEncoding(d_model=in_feat_dim, dropout=0.1)
        self.encoder = HubAndSpokeEncoder(
            in_feat_dim,
            inter_channels,
            encoder_mamba_depth,
            d_state,
            drop_path_rate,
            use_coarse_branches=use_coarse_branches,
            use_residual_paths=use_residual_paths,
            bidirectional=bidirectional,
        )
        fuser_channels = inter_channels if use_coarse_branches else inter_channels[:1]
        self.fuser = SimpleFuser(fuser_channels, final_embedding_dim, num_classes)

    def forward(self, inputs):
        x = inputs.squeeze(-1).squeeze(-1).permute(0, 2, 1)  # (B, T, C_in)
        if self.use_gated_pe:
            x = self.pos_embed(x)
        x = self.dropout(x)
        return self.fuser(self.encoder(x))


def combine_logits(coarse_logits, fine_logits):
    """Final logits: 0.75 * coarse + 0.25 * fine (Sec. 4.1)."""
    return COARSE_WEIGHT * coarse_logits + FINE_WEIGHT * fine_logits
