"""The linear moment maps: `affine_transform`, `LinearLayerCVP`, `EmbeddingCVP`, `Conv2dCVP` and `LoRALinearCVP`.

Var(x W) = Var(x) E[W^2] + E[x]^2 Var(W) for independent input and weights; a deterministic bias moves only the
mean, a stochastic bias adds its variance. `LoRALinearCVP` adds the LoRA factors' posterior to a frozen base weight.
"""

import torch
import torch.nn.functional as F
from torch import nn

from cvp.models.cvp.config import MapMixin, config
from cvp.models.cvp.pair import ParamPair, is_compiling


def affine_transform(
    input: ParamPair,
    weight: ParamPair,
    bias: torch.FloatTensor | None = None,
) -> ParamPair:
    """
    Applies an affine transformation y = x @ W + b to a diagonal Gaussian input distribution, assuming weight and optional bias are also Gaussian.

    Args:
        input: ParamPair with shape [..., In]
        weight: ParamPair with shape [Out, In]
        bias: Optional Tensor with shape [Out]

    Returns:
        ParamPair with shape [..., Out]
    """
    result = input.__matmul__(weight.T)
    if bias is not None:
        result = ParamPair(result.mean + bias.mean, result.var + bias.var)

    return result

class LinearLayerCVP(MapMixin, nn.Linear):
    MAP_KIND = "linear"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight_var = nn.Parameter(torch.zeros_like(self.weight))
        self.bias_var = nn.Parameter(torch.zeros_like(self.bias)) if self.bias is not None else None

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "LinearLayerCVP":
        return cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=linear.bias is not None,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )

    def forward(self, hidden_states: ParamPair) -> ParamPair:
        if config.mean_forward_mode:
            return ParamPair.from_mean(F.linear(hidden_states.mean, self.weight, self.bias))
        output = affine_transform(hidden_states, ParamPair(self.weight, self.weight_var), ParamPair(self.bias, self.bias_var) if self.bias is not None else None)
        return output

################
## Embeddings ##
################

class EmbeddingCVP(MapMixin, nn.Embedding):
    MAP_KIND = "embed"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight_var = nn.Parameter(torch.zeros_like(self.weight))

    @classmethod
    def from_embedding(cls, embedding: nn.Embedding):
        return cls(
            num_embeddings=embedding.num_embeddings,
            embedding_dim=embedding.embedding_dim,
            padding_idx=embedding.padding_idx,
            max_norm=embedding.max_norm,
            norm_type=embedding.norm_type,
            scale_grad_by_freq=embedding.scale_grad_by_freq,
            sparse=embedding.sparse,
            _weight=embedding.weight,
        )

    def forward(self, input: torch.LongTensor) -> ParamPair:
        if config.mean_forward_mode:
            return ParamPair.from_mean(F.embedding(input, self.weight))
        mean = F.embedding(input, self.weight)
        var = F.embedding(input, self.weight_var)
        return ParamPair(mean, var)

###########################
## Convoluational Layers ##
###########################

class Conv2dCVP(MapMixin, nn.Conv2d):
    MAP_KIND = "conv"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.weight_var = nn.Parameter(torch.zeros_like(self.weight))
        self.bias_var = nn.Parameter(torch.zeros_like(self.bias)) if self.bias is not None else None

    @classmethod
    def from_cnn(cls, cnn: nn.Conv2d) -> "Conv2dCVP":
        return cls(
            in_channels=cnn.in_channels,
            out_channels=cnn.out_channels,
            kernel_size=cnn.kernel_size,
            stride=cnn.stride,
            padding=cnn.padding,
            dilation=cnn.dilation,
            groups=cnn.groups,
            bias=cnn.bias is not None,
            padding_mode=cnn.padding_mode,
            device=cnn.weight.device,
            dtype=cnn.weight.dtype,
        )

    def _variance_convs(self, x_var: torch.Tensor | None, x_sq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The two variance convolutions: E[W^2] * Var[X] and Var[W] * E[X^2]; x_var None (a known zero-variance
        input, ParamPair.zero_var): the first is 0 and not computed."""
        var_from_input = 0 if x_var is None else F.conv2d(x_var, self.weight ** 2, None,
            self.stride, self.padding, self.dilation, self.groups)
        var_from_weights = F.conv2d(x_sq, self.weight_var, None,
            self.stride, self.padding, self.dilation, self.groups)
        return var_from_input, var_from_weights

    def forward(self, x: ParamPair) -> ParamPair:
        if config.mean_forward_mode:
            return ParamPair.from_mean(F.conv2d(x.mean, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups))

        # Stochastic convolution - variance from both input and weights
        # E[Y] = E[W] * E[X] + E[b]
        mean_out = F.conv2d(
            x.mean, self.weight, self.bias,
            self.stride, self.padding, self.dilation, self.groups
        )

        # Var[Y] ≈ E[W²] * Var[X] + Var[W] * (E[X²] + Var[X]) (assuming independence)
        # E[X²] = Var[X] + E[X]²
        x_squared_expectation = x.mean ** 2 if x.zero_var else x.var + x.mean ** 2
        x_var = None if x.zero_var else x.var
        # The variance convs run in true float32. cuDNN's TF32 tensor-op algorithms
        # (allow_tf32 defaults True, chosen per process) carry ~1e-3 error relative to
        # the LARGEST summand; variances span many orders of magnitude, so the small
        # outputs of a positive-only sum would otherwise depend on that choice.
        # Under torch.compile the context manager is a graph break (Dynamo cannot enter a
        # _GeneratorContextManager, seen in every compiled BEiT-3 calibration log); compiled
        # callers disable TF32 globally instead (cvp.pipeline.cli does at import), so the flag is
        # only needed on the eager path.
        if is_compiling():
            var_from_input, var_from_weights = self._variance_convs(x_var, x_squared_expectation)
        else:
            with torch.backends.cudnn.flags(allow_tf32=False):
                var_from_input, var_from_weights = self._variance_convs(x_var, x_squared_expectation)

        var_out = var_from_input + var_from_weights

        var_out += self.bias_var.view(1, -1, 1, 1) if self.bias_var is not None else 0

        return ParamPair(mean_out, var_out)


class LoRALinearCVP(MapMixin, nn.Module):
    """The LoRA linear moment map: frozen base weight + uncertain LoRA adaptation.

    Parameters
    ----------
    base_weight : Tensor [out, in]
    lora_A_mean : Tensor [r, in]
    lora_B_mean : Tensor [out, r]
    lora_A_var  : Tensor [r, in]   per-element posterior variance (diag mode)
    lora_B_var  : Tensor [out, r]  per-element posterior variance (diag mode)
    scaling     : float            lora_alpha / lora_r
    bias        : Tensor [out] or None

    Kron-mode buffers (all optional; kron activates when G_A_inv is not None)
    --------------------------------------------------------------------------
    G_A_inv           : Tensor [r, r]    full output-factor inverse of lora_A
    lora_A_A_inv_diag : Tensor [d_in]    diagonal of input-factor inverse of lora_A
    lora_B_G_inv_diag : Tensor [d_out]   diagonal of output-factor inverse of lora_B
    A_B_inv           : Tensor [r, r]    full input-factor inverse of lora_B
    """
    MAP_KIND = "lora"

    def __init__(
        self,
        base_weight: torch.Tensor,
        lora_A_mean: torch.Tensor,
        lora_B_mean: torch.Tensor,
        lora_A_var: torch.Tensor,
        lora_B_var: torch.Tensor,
        scaling: float,
        bias: torch.Tensor | None = None,
        # ── Kron-mode factors ──────────────────────────────────────────────────
        G_A_inv:           torch.Tensor | None = None,
        lora_A_A_inv_diag: torch.Tensor | None = None,
        lora_B_G_inv_diag: torch.Tensor | None = None,
        A_B_inv:           torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.register_buffer("base_weight", base_weight)
        self.register_buffer("bias", bias)
        self.scaling = scaling

        self.register_buffer("lora_A_mean",        lora_A_mean)
        self.register_buffer("lora_B_mean",        lora_B_mean)
        self.register_buffer("lora_A_var",         lora_A_var)
        self.register_buffer("lora_B_var",         lora_B_var)
        self.register_buffer("G_A_inv",            G_A_inv)
        self.register_buffer("lora_A_A_inv_diag",  lora_A_A_inv_diag)
        self.register_buffer("lora_B_G_inv_diag",  lora_B_G_inv_diag)
        self.register_buffer("A_B_inv",            A_B_inv)

    @property
    def kron_mode(self) -> bool:
        return self.G_A_inv is not None and self.A_B_inv is not None

    def forward(self, x: ParamPair, var_scale: float | torch.Tensor = 1.0) -> ParamPair:
        """Propagate (mean, var) through (W_base + scaling * lora_B @ lora_A) @ x."""

        A_m = self.lora_A_mean   # [r, in]
        B_m = self.lora_B_mean   # [out, r]

        delta_W_mean = self.scaling * (B_m @ A_m)   # [out, in]

        out_mean = x.mean @ self.base_weight.T + self.scaling * (x.mean @ A_m.T) @ B_m.T
        if self.bias is not None:
            out_mean = out_mean + self.bias

        if self.maps.lora_collapsed:   # the prior map: element moments of the merged weight, entries independent
            if self.kron_mode:
                raise ValueError("lora_collapsed takes a diagonal posterior, not Kron factors")
            A_v_s, B_v_s = var_scale * self.lora_A_var, var_scale * self.lora_B_var
            dW_var = self.scaling ** 2 * ((B_m ** 2) @ A_v_s + B_v_s @ (A_m ** 2) + B_v_s @ A_v_s)   # [out, in]
            return ParamPair(out_mean, x.var @ ((self.base_weight + delta_W_mean) ** 2).T
                + (x.var + x.mean ** 2) @ dW_var.T)

        base_var  = x.var @ (self.base_weight ** 2).T                    # [*, out]
        cross_var = x.var @ (2 * self.base_weight * delta_W_mean).T      # [*, out]

        if self.kron_mode:
            lora_var = self._lora_var_kron(x, A_m, B_m, var_scale)
        elif self.maps.lora_rank_covariance:
            lora_var = self._lora_var_exact(x, A_m, B_m, var_scale)
        else:
            lora_var = self._lora_var_diag(x, A_m, B_m, var_scale)

        # cross_var can be negative; clamp so total stays ≥ 0, detaching the
        # floor so gradients flow only through lora_var → var_scale.
        floor = -(base_var + lora_var).detach()
        return ParamPair(out_mean, base_var + lora_var + cross_var.clamp(min=floor))

    # ── Diagonal mode ─────────────────────────────────────────────────────────

    def _lora_var_diag(self, x: ParamPair, A_m, B_m, var_scale) -> torch.Tensor:
        """Diagonal approx: rank components of z treated as independent.

        z_v_k = Σ_i [x_v_i*(A_v_ki + A_m_ki²) + x_m_i²*A_v_ki]
        lora_var_j = s² * [Σ_k z_v_k*(B_v_jk + B_m_jk²) + z_m_k²*B_v_jk]
        """
        A_v_s = var_scale * self.lora_A_var   # [r, in]
        B_v_s = var_scale * self.lora_B_var   # [out, r]
        # Inline ParamPair(A_m, A_v_s).T matmul to avoid Dynamo graph break on
        # ParamPair @ ParamPair (isinstance dispatch in __matmul__ is untraceable).
        z_mean = x.mean @ A_m.T
        z_var  = x.var @ (A_v_s + A_m ** 2).T + (x.mean ** 2) @ A_v_s.T
        return self.scaling ** 2 * (
            z_var @ (B_v_s + B_m ** 2).T + z_mean ** 2 @ B_v_s.T
        )

    def _lora_var_exact(self, x: ParamPair, A_m, B_m, var_scale) -> torch.Tensor:
        """Diagonal posteriors, exact for a diagonal input: z = A x with its r x r covariance.

        Cov[z]_kl  = delta_kl Σ_i A_v_ki (x_v_i + x_m_i²) + Σ_i A_m_ki A_m_li x_v_i
        lora_var_j = s² * [Σ_kl B_m_jk B_m_jl Cov[z]_kl + Σ_k B_v_jk (Cov[z]_kk + z_m_k²)]
        """
        A_v_s = var_scale * self.lora_A_var   # [r, in]
        B_v_s = var_scale * self.lora_B_var   # [out, r]
        z_mean = x.mean @ A_m.T
        own = (x.var + x.mean ** 2) @ A_v_s.T                          # [*, r]: the diagonal part, from A's posterior
        shared = (x.var.unsqueeze(-2) * A_m) @ A_m.T                   # [*, r, r]: from the input all components read
        z_var = own + shared.diagonal(dim1=-2, dim2=-1)
        through_mean = ((shared @ B_m.T) * B_m.T).sum(-2) + own @ (B_m ** 2).T   # [*, out]
        return self.scaling ** 2 * (through_mean + (z_var + z_mean ** 2) @ B_v_s.T)

    # ── Kronecker mode ─────────────────────────────────────────────────────────

    def _lora_var_kron(self, x: ParamPair, A_m, B_m, var_scale) -> torch.Tensor:
        """Output variance with the exact r x r rank covariance of a KFAC posterior.

        Cov[z,z] = var_scale * G_A_inv * α_A  +  A_m diag(x_v) A_m^T    [*, r, r]

        α_A = diag(Â_A^{-1}) · (x_v + x_m²)   scalar per token

        lora_var_j = s² * [var_scale * G_B_inv_diag_j * β + diag_j(B_m @ Cov[z,z] @ B_m^T)],
        with β = tr(A_B_inv @ Cov[z,z]) + z_m^T @ A_B_inv @ z_m. The input-side factors stay diagonal.

        The A_m diag(x_v) A_m^T term is computed under no_grad because x_v has no
        gradient w.r.t. var_scale, avoiding storage of the [*, r, d_in] intermediate.
        """
        # α_A: second moment of x projected onto A's input-factor diagonal  [*]
        alpha_A = ((x.var + x.mean ** 2) * self.lora_A_A_inv_diag).sum(-1)

        # Cov[z,z]: weight-uncertainty part (has gradient through var_scale)  [*, r, r]
        Cov_z = var_scale * self.G_A_inv * alpha_A[..., None, None]

        # Input-uncertainty-through-mean-weights part (no gradient w.r.t. var_scale)
        with torch.no_grad():
            Cov_z = Cov_z + torch.einsum('ki,...i,ji->...kj', A_m, x.var, A_m)

        # z_m = A_m @ x_m  [*, r]
        z_m = x.mean @ A_m.T

        # β = tr(A_B_inv @ Cov_z) + z_m^T @ A_B_inv @ z_m   [*]
        trace_term = (self.A_B_inv * Cov_z).sum((-2, -1))
        z_m_Binv   = z_m @ self.A_B_inv                       # [*, r]
        beta = trace_term + (z_m_Binv * z_m).sum(-1)

        # B weight-variance term  [*, out]
        B_var_term  = var_scale * self.lora_B_G_inv_diag * beta[..., None]

        # B mean-projection term: diag(B_m @ Cov_z @ B_m^T)  [*, out]
        BC          = torch.einsum('jr,...rk->...jk', B_m, Cov_z)   # [*, out, r]
        B_mean_term = (BC * B_m).sum(-1)

        return self.scaling ** 2 * (B_var_term + B_mean_term)
