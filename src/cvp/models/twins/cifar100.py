"""The HF ViT-B/16 on CIFAR-100 of the spec family (IVON or KFAC Laplace posterior): its checkpoints
(load_base_state: the plain network and its variances), its legacy scale masks and its students' mean
model. The pipeline adapters set the module globals below on this module; the converter builds the twin
(cvp.pipeline.convert_hf)."""
from pathlib import Path

import torch
from torch import nn
from transformers import ViTConfig, ViTForImageClassification

from cvp.models.loaders import hf_vit_ivon, hf_vit_laplace, vit_v4_key_to_v5
from cvp.models.twins.common import DEVICE

STATE = (   # the run globals that consumers set on this module
    "CHECKPOINT_ROOT", "DEVICE", "HF_MODEL_ID", "LAPLACE_TEMPLATE", "MAP_ROOT", "N_BLOCKS",
    "VARIANCE_SOURCE", "_MASKS",
)

VARIANCE_SOURCE         = "ivon"        # ivon: CHECKPOINT_ROOT/seed<N>/checkpoint.pt; laplace: MAP_ROOT and LAPLACE_TEMPLATE
CHECKPOINT_ROOT         = Path("checkpoints/cifar100_vitb16_ivon")
HF_MODEL_ID             = "google/vit-base-patch16-224"
MAP_ROOT                = Path("checkpoints/cifar100_vitb16_adamw")   # the Laplace posterior's mean network
LAPLACE_TEMPLATE        = Path("checkpoints/cifar100_vitb16_laplace/seed{s}/full_kron.pt")
N_BLOCKS                = 12            # ViT-B/16 depth — architecture, not a knob


def _make_masks(n: int) -> dict[str, list[bool]]:
    """The legacy trainable-position masks of the ViT-B/16's scale layouts (placement.vit_sites "10n+4").

    Position layout (5n + 2 total):
        [0:n]   pre_ln1      — before layernorm_before of each layer
        [n:2n]  post_attn    — after attention residual of each layer
        [2n:3n] pre_ln2      — before layernorm_after of each layer
        [3n:4n] pre_act      — before GELU of each layer
        [4n:5n] post_ffn     — after FFN residual of each layer
        [5n]    pre_final_ln — before final LayerNorm
        [5n+1]  pre_logit    — after classifier head (logit-level variance scale)
        [5n+2:6n+2] q_std    — 6n + 2 layouts only: query-std scale of each layer's attention (QUERY_LIN)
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
        # 7N+2: the 5N+2 above plus one BRANCH-OUTPUT scaling per residual (2N), appended at the
        # end so every existing index keeps its meaning and older masks stay valid.
        "var_all_positions_res":   t*(7*n + 2),
        # 8N+2 appends a POST-ACTIVATION scaling. Two variants so the two new blocks can be
        # attributed separately rather than confounded: _act freezes the branch slots.
        "var_all_positions_act":     t*(5*n + 2) + f*(2*n) + t*n,
        "var_all_positions_res_act": t*(8*n + 2),
        # 10N+4 appends the two LayerNorm OUTPUT scalings per layer, plus the final-LN output and
        # the embedding output. _lnout freezes the branch and post-act slots so it isolates them.
        "var_all_positions_lnout": t*(5*n + 2) + f*(3*n) + t*(2*n) + t*2,
        "var_all_positions_full":  t*(10*n + 4),
        # 6N+2 appends one QUERY-STD scale kappa_q per layer to the 5N+2 (query variance x kappa_q^2, the
        # QUERY_LIN attention only): var_cvp's trainable set plus that block
        "var_cvp_q":               t*n + f*n + t*n + t*n + f*n + [True,  True] + t*n,
        # 11N+4: the "every layer" 10N+4 (var_all_positions_full) plus one QUERY-STD scale kappa_q per layer
        # (QUERY_LIN only), appended after the two 10N+4 tail slots
        "var_all_positions_full_q": t*(11*n + 4),
        # 12N+4: the every-layer 10N+4, the kappa_q block frozen, then one SCORE-VARIANCE scale per layer (the score
        # rules DELTA / SCORE_PROBIT* only: their own site)
        "var_all_positions_full_s": t*(10*n + 4) + f*n + t*n,
    }


_MASKS = _make_masks(N_BLOCKS)


def load_base_state(seed: int) -> tuple[nn.Module, dict]:
    """(plain HF ViT in eval mode, variances) of the seed's checkpoints under VARIANCE_SOURCE."""
    if VARIANCE_SOURCE == "laplace":
        return hf_vit_laplace(MAP_ROOT / f"seed{seed}" / "checkpoint.pt", str(LAPLACE_TEMPLATE).format(s=seed), _hf_config())
    return hf_vit_ivon(CHECKPOINT_ROOT / f"seed{seed}" / "checkpoint.pt", _hf_config())


class ViTMeanWithT(ViTForImageClassification):
    """Stock HF ViT with a learnable temperature for mean-only calibration."""

    def __init__(self, config: ViTConfig):
        super().__init__(config)
        self.log_T = nn.Parameter(torch.zeros(1))
        for name, p in self.named_parameters():
            if name != "log_T":
                p.requires_grad_(False)

    @property
    def T(self) -> torch.Tensor:
        return self.log_T.exp()

    def forward_logits(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return super().forward(pixel_values).logits

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.forward_logits(pixel_values) / self.T


def _hf_config() -> ViTConfig:
    """Stock HF config for the mean-only / attention / sweep methods."""
    return ViTConfig.from_pretrained(HF_MODEL_ID, num_labels=100)


def _raw_state(seed: int):
    """Plain mean weights for the stock-model methods (no variance involved).

    The checkpoints predate transformers 5, whose HF ViT renamed every encoder module
    (vit.encoder.layer.N.attention.attention.query -> vit.layers.N.attention.q_proj). The CVP
    loader was updated in the port and this one was not, so with strict=False the stock methods
    silently kept their random init — 193 of 200 keys unmatched, surfacing only as chance
    accuracy. Rename here, and let the CALLER verify nothing was left over.
    """
    ckpt_path = CHECKPOINT_ROOT / f"seed{seed}" / "checkpoint.pt"
    if not ckpt_path.exists():
        print(f"  Checkpoint not found: {ckpt_path} — skipping")
        return None
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model"]
    return {vit_v4_key_to_v5(k): v for k, v in state.items()}


def _load_stock(model, state, what: str):
    """load_state_dict + refuse a partial load, the way load_hf_vit_from_orig does."""
    bad = model.load_state_dict(state, strict=False).unexpected_keys
    if bad:
        raise SystemExit(f"{len(bad)} checkpoint key(s) matched nothing in {what}, e.g. "
            f"{bad[:5]} — refusing to run on a partly-loaded model")
    return model


def make_mean_model(seed: int):
    state = _raw_state(seed)
    if state is None:
        return None
    return _load_stock(ViTMeanWithT(_hf_config()).to(DEVICE), state, "ViTMeanWithT")
