"""Llama (HF LlamaModel) with LoRA on q_proj / v_proj as a CVP twin: `LlamaCVP`.

One forward propagates the mean and the diagonal variance of a Gaussian LoRA posterior (IVON-LoRA,
Laplace-LoRA) to the logits of the answer-choice tokens at the last position. The twin holds references
to the HF weights. A decoder layer (`LlamaLayerCVP`) runs RMSNorm, the LoRA q / v projections, RoPE,
attention by `attn_mode` (`ATTN_MODES`), o_proj, the residual, RMSNorm, SwiGLU, down_proj and the residual.
At zero LoRA variance the twin reproduces the HF + LoRA forward (tests/core/test_llama_cvp.py).

Usage: `twin = LlamaCVP(llama, head_weight, lora, scaling, inv_freq, attn_mode="q_var")`.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from cvp.models.cvp.activations import swiglu_cvp
from cvp.models.cvp.attention import noisy_query_attention, rope, rope_cos_sin, rope_cvp
from cvp.models.cvp.linear import LoRALinearCVP
from cvp.models.cvp.norms import rmsnorm_cvp
from cvp.models.cvp.pair import ParamPair, residual

ATTN_MODES = ("v_only", "q_var", "q_var_lin")


def linear_cvp(x: ParamPair, w: torch.Tensor) -> ParamPair:
    """Deterministic, bias-free linear layer."""
    return ParamPair(x.mean @ w.T, x.var @ (w ** 2).T)


def scale_var(x: ParamPair, t) -> ParamPair:
    return x if t is None else ParamPair(x.mean, x.var * t)


class LlamaLayerCVP(nn.Module):
    def __init__(self, layer, lora: dict, scaling: float, n_heads: int, attn_mode: str, swiglu: str,
            rmsnorm: str):
        super().__init__()
        attn, mlp = layer.self_attn, layer.mlp
        self.q = LoRALinearCVP(attn.q_proj.base_layer.weight, *lora["q"], scaling)
        self.v = LoRALinearCVP(attn.v_proj.base_layer.weight, *lora["v"], scaling)
        self.w_k, self.w_o = attn.k_proj.weight, attn.o_proj.weight
        self.w_gate, self.w_up, self.w_down = mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight
        self.ln1, self.ln2 = layer.input_layernorm, layer.post_attention_layernorm
        self.n_heads, self.attn_mode, self.swiglu, self.rmsnorm = n_heads, attn_mode, swiglu, rmsnorm

    def _heads(self, t: torch.Tensor) -> torch.Tensor:
        B, S, D = t.shape
        return t.view(B, S, self.n_heads, D // self.n_heads).transpose(1, 2)

    def _merge(self, t: torch.Tensor) -> torch.Tensor:
        B, H, S, d = t.shape
        return t.transpose(1, 2).reshape(B, S, H * d)

    def attn_block(self, mean, var, mask, cos, sin, t_ln1o=None, t_abr=None, t_q=None):
        x = ParamPair(mean, var)
        h = scale_var(rmsnorm_cvp(x, self.ln1.weight, self.ln1.variance_epsilon, self.rmsnorm), t_ln1o)
        scale = (h.mean.shape[-1] // self.n_heads) ** -0.5
        k = rope(self._heads(h.mean @ self.w_k.T), cos, sin)
        v = self.v(h)
        v = ParamPair(self._heads(v.mean), self._heads(v.var))
        if self.attn_mode == "v_only":
            if t_q is not None:
                raise ValueError("t_q scales the query variance, which v_only does not carry")
            lo = (h.mean @ self.q.lora_A_mean.T) @ self.q.lora_B_mean.T
            q_mean = h.mean @ self.q.base_weight.T + self.q.scaling * lo
            q = rope(self._heads(q_mean), cos, sin)
            p = F.softmax((q @ k.transpose(-2, -1)) * scale + mask, dim=-1)
            out = ParamPair(p @ v.mean, p ** 2 @ v.var)
        else:
            q = self.q(h)
            q = scale_var(rope_cvp(ParamPair(self._heads(q.mean), self._heads(q.var)), cos, sin), t_q)
            out = noisy_query_attention(q, k, v, scale, mask, {"q_var": "delta", "q_var_lin": "lin"}[self.attn_mode])
        out = scale_var(linear_cvp(ParamPair(self._merge(out.mean), self._merge(out.var)), self.w_o), t_abr)
        y = residual(x, out)
        return y.mean, y.var

    def mlp_block(self, mean, var, t_ln2o=None, t_act=None, t_mbr=None):
        x = ParamPair(mean, var)
        h = scale_var(rmsnorm_cvp(x, self.ln2.weight, self.ln2.variance_epsilon, self.rmsnorm), t_ln2o)
        a = scale_var(swiglu_cvp(h, self.w_gate, self.w_up, self.swiglu), t_act)
        y = residual(x, scale_var(linear_cvp(a, self.w_down), t_mbr))
        return y.mean, y.var


class LlamaCVP(nn.Module):
    """CVP twin of an HF LlamaModel whose q_proj / v_proj are LoRA-wrapped (each has `.base_layer`).

    lora: one dict per decoder layer, {"q": (A_mean, B_mean, A_var, B_var), "v": (...)}, A [r, in], B [out, r].
    head_weight: [C, hidden] rows of lm_head for the C answer-choice tokens.
    inv_freq: the model's rotary `inv_freq` buffer (transformers 4.4x: layers[0].self_attn.rotary_emb.inv_freq,
        5.x: llama.rotary_emb.inv_freq).

    attn_mode: "v_only" keeps Q and K at their means, so variance flows only through V (CVP's VALUE_ONLY).
    "q_var" adds the q-LoRA variance with attention.noisy_query_attention's "delta" map; "q_var_lin" uses its "lin" map.
    Positions are arange(S) over the left-padded sequence, and pad keys are masked with finfo.min, as in HF.
    """

    def __init__(self, llama, head_weight: torch.Tensor, lora: list, scaling: float, inv_freq: torch.Tensor,
            attn_mode: str = "v_only", swiglu: str = "quadrature", rmsnorm: str = "mvp"):
        super().__init__()
        if attn_mode not in ATTN_MODES:
            raise ValueError(f"unknown attn_mode {attn_mode!r}, expected one of {ATTN_MODES}")
        cfg = llama.config
        self.embed, self.norm, self.head_weight = llama.embed_tokens, llama.norm, head_weight
        self.inv_freq = inv_freq
        self.layers = nn.ModuleList(
            LlamaLayerCVP(layer, lora[i], scaling, cfg.num_attention_heads, attn_mode, swiglu, rmsnorm)
            for i, layer in enumerate(llama.layers))
        self.rmsnorm = rmsnorm

    def forward(self, input_ids, attention_mask, t_attn=None, t_mlp=None, t_logit=None, t_ln1o=None, t_abr=None,
            t_ln2o=None, t_act=None, t_mbr=None, t_fn=None, t_q=None, grad_checkpoint: bool = False) -> ParamPair:
        """Logit ParamPair [B, C] at the last position.

        Each t_* multiplies a variance: t_attn / t_mlp the residual stream after each sub-block, t_logit the logits.
        The "every layer" layout adds t_ln1o / t_ln2o (the RMSNorm outputs), t_abr (the attention branch after o_proj),
        t_act (the SwiGLU output), t_mbr (the MLP branch after down_proj) and t_fn (the final RMSNorm output).
        t_q scales the post-RoPE query variance (q_var / q_var_lin only).
        Shapes: t_attn / t_mlp / t_ln1o / t_abr / t_ln2o / t_act / t_mbr / t_q: None or [n_layers];
        t_logit / t_fn: None or scalar.
        """
        def at(t, i):
            return None if t is None else t[i]
        mean = self.embed(input_ids)
        var = torch.zeros_like(mean)
        B, S, _ = mean.shape
        pos = torch.arange(S, device=mean.device).expand(B, S)
        cos, sin = rope_cos_sin(pos, self.inv_freq, mean.dtype)
        neg = torch.finfo(mean.dtype).min
        causal = torch.ones(S, S, dtype=torch.bool, device=mean.device).tril()
        allowed = causal[None, None] & attention_mask.bool()[:, None, None, :]
        mask = torch.zeros(B, 1, S, S, dtype=mean.dtype, device=mean.device).masked_fill(~allowed, neg)
        for i, layer in enumerate(self.layers):
            sites_attn = (at(t_ln1o, i), at(t_abr, i), at(t_q, i))
            sites_mlp = (at(t_ln2o, i), at(t_act, i), at(t_mbr, i))
            if grad_checkpoint:
                mean, var = checkpoint(layer.attn_block, mean, var, mask, cos, sin, *sites_attn, use_reentrant=False)
            else:
                mean, var = layer.attn_block(mean, var, mask, cos, sin, *sites_attn)
            var = var if t_attn is None else var * t_attn[i]
            if grad_checkpoint:
                mean, var = checkpoint(layer.mlp_block, mean, var, *sites_mlp, use_reentrant=False)
            else:
                mean, var = layer.mlp_block(mean, var, *sites_mlp)
            var = var if t_mlp is None else var * t_mlp[i]
        x = scale_var(rmsnorm_cvp(ParamPair(mean[:, -1], var[:, -1]), self.norm.weight, self.norm.variance_epsilon,
            self.rmsnorm), t_fn)
        return scale_var(linear_cvp(x, self.head_weight), t_logit)
