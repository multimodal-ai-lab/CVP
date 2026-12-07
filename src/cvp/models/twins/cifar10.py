"""The sub-tiny ViT on CIFAR-10 of the spec family: its checkpoint (load_base_state: the plain network and its IVON
variances), its legacy scale masks and its students' mean model. The pipeline adapters set the module
globals below on this module; the converter builds the twin (cvp.pipeline.convert)."""
from pathlib import Path

import torch
from torch import nn

from cvp.models.loaders import subtiny_vit_ivon
from cvp.models.networks import VisionTransformer
from cvp.models.twins.common import DEVICE

STATE = (   # the run globals that consumers set on this module
    "CHECKPOINT_ROOT", "DEVICE", "N_BLOCKS", "_MASKS",
)

CHECKPOINT_ROOT         = Path("checkpoints/cifar10_vitsubtiny_ivon")
N_BLOCKS                = 6             # the ViT's depth — architecture, not a knob


def _make_masks(n: int) -> dict[str, list[bool]]:
    """The legacy trainable-position masks of the sub-tiny ViT's scale layouts (placement.vit_sites "11n+4").

    Position layout (5n + 2 total):
        [0:n]   pre_ln1      — before LayerNorm1 of each block
        [n:2n]  post_attn    — after attention residual of each block
        [2n:3n] pre_ln2      — before LayerNorm2 of each block
        [3n:4n] pre_act      — before GELU of each block
        [4n:5n] post_ffn     — after FFN residual of each block
        [5n]    pre_final_ln — before final LayerNorm
        [5n+1]  pre_logit    — after head (logit-level variance scale)
        [5n+2:6n+2] q_std    — 6n + 2 layouts only: query-std scale of each block's attention (QUERY_LIN)
    The 11n + 4 "every layer" layout (scale placement ablation) appends, after the 5n + 2 above, one scale at the
    output of every layer that does not already enter one:
        [5n+2:6n+2]   ln1_out   — LayerNorm1 output
        [6n+2:7n+2]   ctx_out   — attention context, before the output projection (the attention-internal site)
        [7n+2:8n+2]   attn_out  — attention branch output, before the residual sum
        [8n+2:9n+2]   ln2_out   — LayerNorm2 output
        [9n+2:10n+2]  act_out   — GELU output
        [10n+2:11n+2] ffn_out   — FFN branch output, before the residual sum
        [11n+2]       embed_out — the token sequence after the patch and position embedding
        [11n+3]       final_out — final LayerNorm output
    The 12n + 4 layout (attention ablation) appends one score-variance scale per block:
        [11n+4:12n+4] score_var — the pre-softmax score variance (DELTA / SCORE_PROBIT* only)
    (the query and key variances need no site: CVP's attention weights come from their means).
    """
    f, t = [False], [True]
    return {
        "var_per_sub_block":       f*n + t*n + f*n + f*n + t*n + [False, False],
        "var_per_sub_block_logit": f*n + t*n + f*n + f*n + t*n + [False, True],
        "var_pre_ln":              t*n + f*n + t*n + f*n + f*n + [True,  False],
        "var_pre_act":             f*n + f*n + f*n + t*n + f*n + [False, True],
        "var_cvp":                 t*n + f*n + t*n + t*n + f*n + [True,  True],
        # var_logit: only the logit-level variance scale — Streamlining's single
        # scalar, fitted through the same per-position machinery.
        "var_logit":               f*(5*n) + [False, True],
        "var_all_positions":       t*(5*n + 2),
        # var_weights: every T frozen at 1 -- the weight variances are the parameters (VAR_WEIGHTS)
        "var_weights":             f*(5*n + 2),
        # 6N+2: the 5N+2 above plus one QUERY-STD scale kappa_q per block (query variance x kappa_q^2, the
        # QUERY_LIN attention only), appended at the end so every existing index keeps its meaning
        "var_cvp_q":               t*n + f*n + t*n + t*n + f*n + [True,  True] + t*n,
        # 11N+4: one scale at every layer output (var_layer) / without the attention-internal context site
        "var_layer":               t*(11*n + 4),
        "var_layer_noattn":        t*(5*n + 2) + t*n + f*n + t*(4*n) + [True, True],
        # 12N+4: var_layer_noattn plus one score-variance scale per block (the score rules' own site)
        "var_layer_noattn_s":      t*(5*n + 2) + t*n + f*n + t*(4*n) + [True, True] + t*n,
    }


_MASKS = _make_masks(N_BLOCKS)


def load_base_state(seed: int) -> tuple[nn.Module, dict]:
    """(plain network in eval mode, IVON variances) of the seed's checkpoint."""
    return subtiny_vit_ivon(CHECKPOINT_ROOT / f"seed{seed}" / "checkpoint.pt")


class VisionTransformerMean(VisionTransformer):
    """Stock VisionTransformer with a learnable temperature for mean-only calibration."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.log_T = nn.Parameter(torch.zeros(1))
        for name, p in self.named_parameters():
            if name != "log_T":
                p.requires_grad_(False)

    @property
    def T(self) -> torch.Tensor:
        return self.log_T.exp()

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_logits(x) / self.T


def _raw_state(seed: int):
    ckpt_path = CHECKPOINT_ROOT / f"seed{seed}" / "checkpoint.pt"
    if not ckpt_path.exists():
        print(f"  Checkpoint not found: {ckpt_path} — skipping")
        return None
    return torch.load(ckpt_path, map_location="cpu", weights_only=False)["model"]


def make_mean_model(seed: int):
    state = _raw_state(seed)
    if state is None:
        return None
    model = VisionTransformerMean().to(DEVICE)
    model.load_state_dict(state, strict=False)
    return model
