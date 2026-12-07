"""The attention moment maps: scaled dot-product attention of a twin, and RoPE / causal attention for decoder LMs.

- `attention_moments`, `attention_moments_from_qkv`: the context's moments under config.attention_strategy.
- `attention_score_moments`, `multiway_score_moments`, `probit_correct`: closed-form score moments (score_probit).
- `rope_cvp`, `noisy_query_attention`: RoPE on a pair and causal attention with an uncertain query (Llama).
- `fused_value_only`, `can_fuse`: value-only attention through two fused attention kernels, the same moments without
    an n x n matrix in memory; the kernel passes no gradient through its log-sum-exp, so `can_fuse` admits only calls
    that need no gradient (values equal to rounding: tests/core/test_fused_attention.py).
"""
import math

import torch
import torch.nn.functional as F

from cvp.models.cvp.config import AttentionVarianceStrategy, MapConfig, config
from cvp.models.cvp.generic import sampled_moments
from cvp.models.cvp.linear import affine_transform
from cvp.models.cvp.pair import ParamPair

PROBIT_LAMBDA = math.pi / 8.0   # Bishop's probit scaling


# ── value-only attention through fused kernels ─────────────────────────────────────────────────────────────────

_FUSED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)   # what the CUDA kernel accepts
_BIAS_ALIGN = 16   # the memory-efficient kernel wants the bias rows padded to a multiple of this many elements


def _as_bias(mask: torch.Tensor | None, shape: tuple, dtype: torch.dtype) -> torch.Tensor | None:
    """An additive mask broadcastable to `shape` (B, h, n_q, n_k) as the kernel's bias: padded on the key axis to
    _BIAS_ALIGN (the padding sliced off again, so only the strides change) and expanded over the heads as a view."""
    if mask is None:
        return None
    mask = mask.to(dtype)
    while mask.dim() < 4:
        mask = mask.unsqueeze(0)
    n_k = shape[-1]
    pad = (-n_k) % _BIAS_ALIGN
    if pad:
        mask = F.pad(mask.expand(*mask.shape[:-1], n_k), (0, pad))[..., :n_k]
    return mask.expand(shape)


def sdpa_lse(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float,
        mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """(softmax(scale q k^T + mask) v, row log-sum-exp of the scores) from one fused attention kernel; 4-D inputs."""
    if q.is_cuda:
        bias = _as_bias(mask, (q.shape[0], q.shape[1], q.shape[2], k.shape[2]), q.dtype)
        out, lse = torch.ops.aten._scaled_dot_product_efficient_attention(q, k, v, bias, True, scale=scale)[:2]
    else:
        out, lse = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(q, k, v, 0.0, False, attn_mask=mask,
            scale=scale)
    return out, lse[..., :q.shape[2]]


def fused_value_only(Q: torch.Tensor, K: torch.Tensor, V_mean: torch.Tensor, V_var: torch.Tensor, scale: float,
        mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """(A mu_V, (A * A) Var_V) with A = softmax(scale Q K^T + mask), from two fused attention calls.

    A_ij^2 = softmax(2 scale Q K^T + 2 mask)_ij * exp(LSE2_i - 2 LSE1_i), with LSE1 / LSE2 the row log-sum-exp
    of the scores at the scale and at twice the scale. So the variance is one fused call on Var_V at twice the
    scale, rescaled per row.

    Q, K, V_*: (B, h, n, d) or (B*h, n, d) (BEiT-3's layout, run as one head); mask additive, broadcastable to the
    scores, large negative or -inf where masked.
    """
    three_d = Q.dim() == 3
    if three_d:
        Q, K, V_mean, V_var = (t.unsqueeze(1) for t in (Q, K, V_mean, V_var))
        mask = None if mask is None else mask.unsqueeze(1) if mask.dim() == 3 else mask
    mean, lse1 = sdpa_lse(Q, K, V_mean, scale, mask)
    var, lse2 = sdpa_lse(Q, K, V_var, 2 * scale, None if mask is None else 2 * mask)
    var = var * torch.exp(lse2 - 2 * lse1).unsqueeze(-1)
    return (mean.squeeze(1), var.squeeze(1)) if three_d else (mean, var)


def can_fuse(*tensors: torch.Tensor) -> bool:
    """The fused path applies: CUDA tensors of a dtype the kernel takes, and no gradient needed through them."""
    t0 = tensors[0]
    return (t0.is_cuda and t0.dtype in _FUSED_DTYPES
        and not (torch.is_grad_enabled() and any(t.requires_grad for t in tensors)))



def attention_score_moments(
    x_q: ParamPair,
    x_kv: ParamPair,
    W_q: ParamPair,
    b_q: ParamPair | None,
    W_k: ParamPair,
    b_k: ParamPair | None,
    num_heads: int,
    scale: float,
    tier: int = 2,
    diag_correction: bool = True,
    self_attention: bool = True,
    exact_cross: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form mean and variance of the pre-softmax attention scores.

    Batched over batch and heads. Under the
    CVP assumptions (Gaussian diagonal activations independent across tokens, Gaussian
    diagonal weights, W_Q independent of W_K):

        Var[S_ij] = (C_ij + P_ij) / d_k

        C_ij = sum_h ( A_ih*Btil_jh + Atil_ih*B_jh + Atil_ih*Btil_jh )   weight uncertainty
        P_ij = sg_i^T (G mu_j)^2 + sg_j^T (G^T mu_i)^2 + sg_i^T G^2 sg_j  input uncertainty

    where G = mQ mK^T. This is strictly more accurate than the ParamPair matmul used by
    QK_THEN_DROP, which treats the per-head entries of q_i as mutually independent when in
    fact they share the token's activation vector.

    The Q/K biases are carried: this model's projections have them, and
    dropping them fails the analytic-vs-MC gate for a reason unrelated to the derivation.
    A random bias shifts E[q|x] by mu_b and adds v_b to Var[q|x], which is exactly the
    substitution a -> a + mu_b, alpha -> alpha + v_b below.

    Args:
        tier: 1 -> weight-uncertainty term C only (~3x the cost of QK^T);
            2 -> full expression (~3H x, since G does not factor over heads).
        diag_correction: apply the i==j mean correction. Only meaningful for
            self-attention, where q_i and k_i share the same token.
        self_attention: whether x_q and x_kv are the same tensor.
        exact_cross: tier 2 only. False drops term (iii), leaving the plain first-order
            delta method on the bilinear form.

    Returns:
        (mu_S, var_S), both (B, num_heads, N_q, N_kv), already scaled by `scale`.
    """
    _B, N_q, D_in = x_q.mean.shape
    N_kv = x_kv.mean.shape[1]
    head_dim = W_q.mean.shape[0] // num_heads

    # nn.Linear stores (D_out, D_in) and the model computes x @ W.T, so
    # mQ of shape (d, d_k) is this weight's head slice, transposed.
    def _heads(w):
        return w.view(num_heads, head_dim, D_in).transpose(-1, -2)   # (h, D_in, head_dim)

    mQ, vQ = _heads(W_q.mean), _heads(W_q.var)
    mK, vK = _heads(W_k.mean), _heads(W_k.var)

    mu_q, sg_q = x_q.mean, x_q.var
    mu_kv, sg_kv = x_kv.mean, x_kv.var
    sq_q, sq_kv = mu_q ** 2 + sg_q, mu_kv ** 2 + sg_kv

    # E[q | x = mu] and the two second-moment pieces, per head.  (B, h, N, head_dim)
    # `a_raw`/`b_raw` are the bias-free projections, kept only to expand E[(x^T mQ + mu_b)^2]
    # without recomputing; everything downstream uses the bias-inclusive `a`/`b`.
    a_raw = torch.einsum("bnd,hdk->bhnk", mu_q, mQ)
    alpha = torch.einsum("bnd,hdk->bhnk", sq_q, vQ)
    A = a_raw ** 2 + torch.einsum("bnd,hdk->bhnk", sg_q, mQ ** 2)
    b_raw = torch.einsum("bnd,hdk->bhnk", mu_kv, mK)
    beta = torch.einsum("bnd,hdk->bhnk", sq_kv, vK)
    Bm = b_raw ** 2 + torch.einsum("bnd,hdk->bhnk", sg_kv, mK ** 2)
    a, b = a_raw, b_raw

    # (h, 1, head_dim): the singleton token axis keeps these broadcasting against
    # (B, h, N, head_dim) rather than aligning head against the token dimension.
    if b_q is not None:
        mb = b_q.mean.view(num_heads, 1, head_dim)
        A = A + 2 * a_raw * mb + mb ** 2   # E[(x^T mQ + mu_b)^2] expanded
        a = a_raw + mb
        alpha = alpha + b_q.var.view(num_heads, 1, head_dim)
    if b_k is not None:
        mbk = b_k.mean.view(num_heads, 1, head_dim)
        Bm = Bm + 2 * b_raw * mbk + mbk ** 2
        b = b_raw + mbk
        beta = beta + b_k.var.view(num_heads, 1, head_dim)

    # Mean: E[S_ij] = mu_i^T G mu_j, computed as a @ b^T so G is never formed here.
    mu_S = a @ b.transpose(-2, -1)
    C = A @ beta.transpose(-2, -1) + alpha @ Bm.transpose(-2, -1) + alpha @ beta.transpose(-2, -1)

    if diag_correction and self_attention and N_q == N_kv:
        # Sec 3.2: q_i and k_i share x_i, so E[S_ii] gains sum_a G_aa * sg_ia.
        g_diag = (mQ * mK).sum(-1)                            # (h, D_in)
        corr = torch.einsum("bnd,hd->bhn", sg_q, g_diag)      # (B, h, N)
        mu_S = mu_S + torch.diag_embed(corr)

    if tier >= 2:
        # G is (D_in, D_in) per head and does not factor through head_dim — this is the
        # ~H-fold cost premium of tier 2.
        G2 = (mQ @ mK.transpose(-2, -1)) ** 2 if exact_cross else None   # (h, D_in, D_in)
        # These contract token i's input variance against the OTHER token's full projection
        # mean, so they take the bias-inclusive a/b — the derivation gives sum_h a_h mK_h
        # with a_h = E[q_ih], and the bias shifts that mean. Only G itself is bias-free.
        Gm = torch.einsum("bhmk,hdk->bhmd", b, mQ)            # G mu_j
        Gt = torch.einsum("bhnk,hdk->bhnd", a, mK)            # G^T mu_i
        P = torch.einsum("bnd,bhmd->bhnm", sg_q, Gm ** 2)     # (i)
        P = P + torch.einsum("bhnd,bmd->bhnm", Gt ** 2, sg_kv)   # (ii)
        if exact_cross:
            # (iii) contracted in two explicit steps rather than one three-operand einsum,
            # so the intermediate is (B, h, N_q, D) and never a (D, D)-sized batch product.
            P = P + torch.einsum("bhne,bme->bhnm",
                                torch.einsum("bnd,hde->bhne", sg_q, G2), sg_kv)
        var_S = C + P
    else:
        var_S = C

    return mu_S * scale, (var_S * scale ** 2).clamp(min=0)


def multiway_score_moments(
    x_q: ParamPair,
    x_kv: ParamPair,
    q_proj: dict,
    k_proj: dict,
    split: int,
    num_heads: int,
    scale: float,
    tier: int = 2,
    diag_correction: bool = True,
    self_attention: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """attention_score_moments for a multiway attention (BEiT-3): the first `split` tokens are projected by the image
    weights and the rest by the text weights (split -1: all image, 0: all text), so every (query modality, key
    modality) block of the score matrix has its own (W_q, W_k). Each block is attention_score_moments on that block's
    tokens; its terms involve only token i's and token j's moments and their own projections, so the assembled matrix
    is exact under the same assumptions. The i == j correction needs the same token on both sides, i.e. the diagonal
    blocks of a self-attention.

    Args:
        q_proj, k_proj: {"image": (W, b), "text": (W, b)}, ParamPairs (b may be None), as attention_score_moments.
        split: the multiway split position of the token axis.

    Returns:
        (mu_S, var_S), both (B, num_heads, N_q, N_kv), scaled by `scale`.
    """
    def parts(x: ParamPair) -> list:
        n = x.mean.shape[1]
        if split == -1:
            return [("image", slice(0, n))]
        if split == 0:
            return [("text", slice(0, n))]
        return [("image", slice(0, split)), ("text", slice(split, n))]

    def take(x: ParamPair, s: slice) -> ParamPair:
        return ParamPair(x.mean[:, s], x.var[:, s])

    rows = []
    for qm, qs in parts(x_q):
        cols = []
        for km, ks in parts(x_kv):
            cols.append(attention_score_moments(take(x_q, qs), take(x_kv, ks), *q_proj[qm], *k_proj[km], num_heads,
                scale, tier=tier, diag_correction=diag_correction, self_attention=self_attention and qs == ks))
        rows.append(tuple(torch.cat(c, dim=-1) for c in zip(*cols)))
    mu_S, var_S = (torch.cat(r, dim=-2) for r in zip(*rows))
    return mu_S, var_S


def probit_correct(mu_S: torch.Tensor, var_S: torch.Tensor) -> torch.Tensor:
    """Mean-field / probit correction to E[softmax(S)], applied per row."""
    return F.softmax(mu_S / torch.sqrt(1.0 + PROBIT_LAMBDA * var_S), dim=-1)


def value_cross_covariance(
    attn_weights: torch.Tensor,
    x_kv: ParamPair,
    W_v: ParamPair,
    b_v: ParamPair | None,
    num_heads: int,
) -> torch.Tensor:
    """The cross-token covariance that `A @ V` drops.

    The context is a weighted sum over tokens, out_i = sum_j A_ij V_j, whose variance is

        Var[out_i] = sum_j A_ij^2 Var[V_j]  +  sum_{j != k} A_ij A_ik Cov[V_j, V_k]

    but the ParamPair matmul keeps only the first sum. Every token's value vector is
    produced by the SAME sampled W_v, so the dropped covariances are large and positive.

    Under the tokens-independent assumption CVP already makes, the covariance collapses to
    Cov[V_jc, V_kc] = sum_a mu_ja mu_ka vW_ac for j != k, so the whole double sum factorises:

        sum_a vW_ac [ (A mu)_ia^2 - (A^2 mu^2)_ia ]  +  vb_c [ 1 - sum_j A_ij^2 ]

    No (N, N) covariance is ever formed — two matmuls in input space plus a contraction with
    the value-weight variances. The bias term appears because a shared bias draw is common
    to every token, so its contribution is (sum_j A_ij)^2 = 1 rather than sum_j A_ij^2.

    Assumes a deterministic attention map; with a random A there are further terms.

    Args:
        attn_weights: (..., N_q, N_kv) attention map, in head format.
        x_kv:         key/value input moments, (B, N_kv, D_in).
        W_v:          value weight ParamPair, (D_out, D_in).
        b_v:          value bias ParamPair, or None.

    Returns: the correction to add to the context variance, in head format.
    """
    _B, _N_kv, D_in = x_kv.mean.shape
    head_dim = W_v.mean.shape[0] // num_heads
    vW = W_v.var.view(num_heads, head_dim, D_in).transpose(-1, -2)   # (h, D_in, head_dim)

    mu = x_kv.mean
    a_mu = torch.einsum("bhnm,bmd->bhnd", attn_weights, mu)
    a2_mu2 = torch.einsum("bhnm,bmd->bhnd", attn_weights ** 2, mu ** 2)
    cross = torch.einsum("bhnd,hdc->bhnc", a_mu ** 2 - a2_mu2, vW)
    if b_v is not None:
        vb = b_v.var.view(num_heads, 1, head_dim)
        cross = cross + vb * (1.0 - (attn_weights ** 2).sum(-1)).unsqueeze(-1)
    return cross


def _softmax_delta(logits: ParamPair) -> tuple[torch.Tensor, torch.Tensor]:
    """Delta-method (first-order Jacobian) linearisation of softmax.

    Returns corrected (mean, var) of softmax output.

    mean: second-order corrected E[softmax(a)]:
        p + 0.5·p·[(1-2p)·σ² − Σ_j p_j·(1-2p_j)·σ²_j]

    var: Jacobian variance Var[p_i] = p_i²·[σ²_i·(1-2p_i) + Σ_j p_j²·σ²_j]
    """
    p = F.softmax(logits.mean, dim=-1)
    s = logits.var
    correction = (p * (1 - 2 * p) * s).sum(-1, keepdim=True)
    mean = p + 0.5 * p * ((1 - 2 * p) * s - correction)
    S_w = (p ** 2 * s).sum(-1, keepdim=True)
    var = (p ** 2 * ((1 - 2 * p) * s + S_w)).clamp(min=0)
    return mean, var


def output_projection(ctx: ParamPair, layer, maps: MapConfig = config) -> ParamPair:
    """layer(ctx) for the attention output projection (a LinearLayerCVP). Under DETERMINISTIC (maps'
    attention_strategy) the context carries no variance, so its input-variance product is skipped: mean W mu + b,
    variance mu^2 Var[W] + Var[b], the same values without the zero matmul (so a FLOP count shows the map's real
    cost)."""
    if maps.attention_strategy != AttentionVarianceStrategy.DETERMINISTIC or config.mean_forward_mode:
        return layer(ctx)
    m = ctx.mean
    return ParamPair(F.linear(m, layer.weight, layer.bias),
        F.linear(m * m, layer.weight_var, layer.bias_var if layer.bias is not None else None))


_SCORE_VAR_STRATEGIES = (AttentionVarianceStrategy.DELTA, AttentionVarianceStrategy.SCORE_PROBIT,
    AttentionVarianceStrategy.SCORE_PROBIT_DELTA)   # the strategies that propagate a score variance (s_var_scale)


def attention_moments(
    x_q: ParamPair,
    x_kv: ParamPair,
    W_q: ParamPair,
    b_q: ParamPair | None,
    W_k: ParamPair,
    b_k: ParamPair | None,
    W_v: ParamPair,
    b_v: ParamPair | None,
    num_heads: int,
    scale: float,
    attention_mask: torch.Tensor | None = None,
    head_mask: torch.Tensor | None = None,
    strategy: AttentionVarianceStrategy = AttentionVarianceStrategy.VALUE_ONLY,
    attn_temp=None,
    q_var_scale=None,
    s_var_scale=None,
    maps: MapConfig = config,
) -> ParamPair:
    """Variance-propagating scaled dot-product attention.

    Args:
        x_q:            Query input, shape (B, N_q, D).
        x_kv:           Key/value input, shape (B, N_kv, D). Pass x_q for self-attention.
        W_q, W_k, W_v:  Weight ParamPairs, shape (D_out, D_in).
        b_q, b_k, b_v:  Bias ParamPairs, shape (D_out,), or None.
        num_heads:      Number of attention heads.
        scale:          Attention scaling factor, typically 1 / sqrt(head_dim).
        attention_mask: Additive mask broadcastable to (B, num_heads, N_q, N_kv).
                        Values below -1e4 are treated as masked positions.
        head_mask:      Multiplicative per-head mask tensor.
        strategy:       Variance propagation strategy (see AttentionVarianceStrategy).
        attn_temp:      Optional temperature scalar or (B, N_q, 1) per-token tensor.
                        Divides the fully-projected Q (including bias) before QK^T,
                        equivalent to dividing attention scores by attn_temp.
        q_var_scale:    QUERY_LIN only: multiplies the query variance (a label-free variance
                        scale that can absorb the dropped key variance).
        s_var_scale:    DELTA / SCORE_PROBIT / SCORE_PROBIT_DELTA only: multiplies the variance of the
                        pre-softmax scores (a label-free scale on the score-variance site).
        maps:          The map fields read here (score tier, value covariance, softmax samples); default the
                        global config.

    Returns:
        ParamPair of shape (B, N_q, D_out).

    To switch from raw ParamPair weights to LinearLayerCVP modules, replace each
    (W_x, b_x) pair with (ParamPair(module.weight, module.weight_var),
    ParamPair(module.bias, module.bias_var)) at the call site.
    """
    if q_var_scale is not None and strategy != AttentionVarianceStrategy.QUERY_LIN:
        raise ValueError(f"q_var_scale needs the QUERY_LIN strategy, got {strategy}")
    if s_var_scale is not None and strategy not in _SCORE_VAR_STRATEGIES:
        raise ValueError(f"s_var_scale needs a score-variance strategy, got {strategy}")
    B, N_q, _D = x_q.mean.shape
    N_kv = x_kv.mean.shape[1]
    D_out = W_q.mean.shape[0]
    head_dim = D_out // num_heads

    if config.mean_forward_mode:
        Q = x_q.mean @ W_q.mean.T + (b_q.mean if b_q is not None else 0)
        if attn_temp is not None:
            Q = Q / attn_temp
        K = x_kv.mean @ W_k.mean.T + (b_k.mean if b_k is not None else 0)
        V = x_kv.mean @ W_v.mean.T + (b_v.mean if b_v is not None else 0)
        Q = Q.view(B, N_q, num_heads, head_dim).transpose(1, 2)
        K = K.view(B, N_kv, num_heads, head_dim).transpose(1, 2)
        V = V.view(B, N_kv, num_heads, head_dim).transpose(1, 2)
        attn_logits = Q @ K.transpose(-2, -1) * scale
        if attention_mask is not None:
            attn_logits = attn_logits + attention_mask
        attn_weights = F.softmax(attn_logits, dim=-1)
        if head_mask is not None:
            attn_weights = attn_weights * head_mask
        context = (attn_weights @ V).transpose(1, 2).contiguous().view(B, N_q, D_out)
        return ParamPair.from_mean(context)

    def _to_heads_pp(x: ParamPair, N: int) -> ParamPair:
        return x.view(B, N, num_heads, head_dim).transpose(1, 2)

    def _from_heads_pp(x: ParamPair) -> ParamPair:
        return x.transpose(1, 2).contiguous().view(B, N_q, D_out)

    if strategy in (AttentionVarianceStrategy.VALUE_ONLY, AttentionVarianceStrategy.QK_THEN_DROP,
                    AttentionVarianceStrategy.DELTA, AttentionVarianceStrategy.DETERMINISTIC,
                    AttentionVarianceStrategy.QUERY_LIN):
        if strategy in (AttentionVarianceStrategy.VALUE_ONLY, AttentionVarianceStrategy.DETERMINISTIC):
            Q = x_q.mean @ W_q.mean.T + (b_q.mean if b_q is not None else 0)   # (B, N_q, D_out)
            if attn_temp is not None:
                Q = Q / attn_temp
            K = x_kv.mean @ W_k.mean.T + (b_k.mean if b_k is not None else 0)  # (B, N_kv, D_out)
            Q = Q.view(B, N_q, num_heads, head_dim).transpose(1, 2)   # plain tensor (B, h, N_q, head_dim)
            K = K.view(B, N_kv, num_heads, head_dim).transpose(1, 2)  # plain tensor (B, h, N_kv, head_dim)
        elif strategy == AttentionVarianceStrategy.QUERY_LIN:   # noisy query, keys from the means
            Q_pp = affine_transform(x_q, W_q, b_q)  # ParamPair (B, N_q, D_out)
            if attn_temp is not None:
                Q_pp = ParamPair(Q_pp.mean / attn_temp, Q_pp.var / attn_temp ** 2)
            Q = _to_heads_pp(Q_pp, N_q)
            K = x_kv.mean @ W_k.mean.T + (b_k.mean if b_k is not None else 0)
            K = K.view(B, N_kv, num_heads, head_dim).transpose(1, 2)
        else:  # QK_THEN_DROP or DELTA
            Q_pp = affine_transform(x_q, W_q, b_q)  # ParamPair (B, N_q, D_out)
            if attn_temp is not None:
                Q_pp = ParamPair(Q_pp.mean / attn_temp, Q_pp.var)
            Q = _to_heads_pp(Q_pp, N_q)    # ParamPair (B, h, N_q, head_dim)
            K = _to_heads_pp(affine_transform(x_kv, W_k, b_k), N_kv)  # ParamPair (B, h, N_kv, head_dim)
        if strategy == AttentionVarianceStrategy.DETERMINISTIC:   # the values' variance is never used: not computed
            V = _to_heads_pp(ParamPair.from_mean(x_kv.mean @ W_v.mean.T + (b_v.mean if b_v is not None else 0)), N_kv)
        else:
            V = _to_heads_pp(affine_transform(x_kv, W_v, b_v), N_kv)  # ParamPair (B, h, N_kv, head_dim)
        context = attention_moments_from_qkv(Q, K, V, scale, attention_mask, head_mask, strategy,
                                        value_cov=(x_kv, W_v, b_v, num_heads), q_var_scale=q_var_scale,
                                        s_var_scale=s_var_scale, maps=maps)
        return _from_heads_pp(context)

    elif strategy in (AttentionVarianceStrategy.SCORE_PROBIT,
                    AttentionVarianceStrategy.SCORE_PROBIT_DELTA):
        # The closed form needs the token moments and the projection weights themselves,
        # not the projected Q/K, so this cannot go through attention_moments_from_qkv.
        mu_S, var_S = attention_score_moments(
            x_q, x_kv, W_q, b_q, W_k, b_k, num_heads, scale,
            tier=maps.attention_score_tier,
            diag_correction=maps.attention_score_diag_correction,
            self_attention=x_q is x_kv,
        )
        if attn_temp is not None:
            # attn_temp divides the projected Q, i.e. an entire row of scores; dividing the
            # score moments is the same operation, with the variance scaled by its square.
            at = attn_temp.unsqueeze(1) if isinstance(attn_temp, torch.Tensor) else attn_temp
            mu_S, var_S = mu_S / at, var_S / (at ** 2)
        if s_var_scale is not None:
            var_S = var_S * s_var_scale
        if attention_mask is not None:
            masked = (attention_mask < -1e4).expand_as(var_S)
            mu_S = mu_S + attention_mask
            var_S = var_S.masked_fill(masked, 0.0)

        V = _to_heads_pp(affine_transform(x_kv, W_v, b_v), N_kv)
        if strategy == AttentionVarianceStrategy.SCORE_PROBIT:
            attn_weights = probit_correct(mu_S, var_S)
            if head_mask is not None:
                attn_weights = attn_weights * head_mask
            out = attn_weights @ V
            if maps.attention_value_covariance:
                out = ParamPair(out.mean,
                                out.var + value_cross_covariance(attn_weights, x_kv, W_v,
                                                                b_v, num_heads))
            return _from_heads_pp(out)

        attn_mean, attn_var = _softmax_delta(ParamPair(mu_S, var_S))
        if head_mask is not None:
            attn_mean = attn_mean * head_mask
            attn_var = attn_var * head_mask ** 2
        out_mean = attn_mean @ V.mean
        out_var = torch.matmul(attn_var, V.var + V.mean ** 2) + torch.matmul(attn_mean ** 2, V.var)
        return _from_heads_pp(ParamPair(out_mean, out_var))

    elif strategy == AttentionVarianceStrategy.SAMPLING:   # self-attention: one input draw feeds Q, K and V
        def attend(p, xq, xkv):
            Q = F.linear(xq, p["W_q"], p.get("b_q"))
            if attn_temp is not None:
                Q = Q / attn_temp
            Q = Q.reshape(B, N_q, num_heads, head_dim).transpose(1, 2)
            K = F.linear(xkv, p["W_k"], p.get("b_k")).reshape(B, N_kv, num_heads, head_dim).transpose(1, 2)
            V = F.linear(xkv, p["W_v"], p.get("b_v")).reshape(B, N_kv, num_heads, head_dim).transpose(1, 2)
            logits = Q @ K.transpose(-2, -1) * scale
            if attention_mask is not None:
                logits = logits + attention_mask
            weights = F.softmax(logits, dim=-1)
            if head_mask is not None:
                weights = weights * head_mask
            return (weights @ V).transpose(1, 2).reshape(B, N_q, D_out)

        params = {"W_q": W_q, "W_k": W_k, "W_v": W_v} | {k: b for k, b in (("b_q", b_q), ("b_k", b_k), ("b_v", b_v))
            if b is not None}
        if x_q is x_kv:
            return sampled_moments(lambda p, x: attend(p, x, x), (x_q,), params, maps.attention_samples)
        return sampled_moments(attend, (x_q, x_kv), params, maps.attention_samples)

    raise ValueError(f"Unknown attention variance strategy: {strategy}")


def attention_moments_from_qkv(
    Q: "ParamPair | torch.Tensor",
    K: "ParamPair | torch.Tensor",
    V: "ParamPair",
    scale: float,
    attention_mask: torch.Tensor | None = None,
    head_mask: torch.Tensor | None = None,
    strategy: AttentionVarianceStrategy = AttentionVarianceStrategy.VALUE_ONLY,
    value_cov: tuple | None = None,
    q_var_scale=None,
    s_var_scale=None,
    maps: MapConfig = config,
) -> "ParamPair":
    """Core attention step on already-projected Q, K, V tensors (no projection, no reshape).

    Computes QK^T → scale → mask → softmax → ×V and returns a ParamPair with the
    same leading dimensions as the inputs. The caller is responsible for reshaping
    to/from head format before and after the call.

    Works with any leading-dim convention: (B, h, N, head_dim) for ViT/ViLT or
    (B*h, N, head_dim) for BEiT-3.

    Args:
        Q: Query — plain tensor for VALUE_ONLY, ParamPair for QK_THEN_DROP.
        K: Key  — plain tensor for VALUE_ONLY, ParamPair for QK_THEN_DROP.
        V: Value ParamPair; uncertainty always propagates to the output.
        scale: Attention scaling factor (typically 1/sqrt(head_dim)).
        attention_mask: Additive mask broadcastable to Q's leading dims + (N_q, N_kv).
                        Positions with value < -1e4 are treated as masked.
        head_mask: Multiplicative mask applied to attention weights after softmax.
        strategy: VALUE_ONLY, QK_THEN_DROP, or DETERMINISTIC. SAMPLING is not supported here;
            use attention_moments for full MC sampling.
        maps: The map fields read here (attention_value_covariance); default the global config.

    Returns:
        ParamPair of shape matching the leading dims of Q, last dim = head_dim.
    """
    if q_var_scale is not None and strategy != AttentionVarianceStrategy.QUERY_LIN:
        raise ValueError(f"q_var_scale needs the QUERY_LIN strategy, got {strategy}")
    if s_var_scale is not None and strategy != AttentionVarianceStrategy.DELTA:
        raise ValueError(f"s_var_scale needs the DELTA strategy here, got {strategy}")
    if strategy == AttentionVarianceStrategy.DETERMINISTIC:
        Q_det = Q.mean if isinstance(Q, ParamPair) else Q
        K_det = K.mean if isinstance(K, ParamPair) else K
        V_det = V.mean if isinstance(V, ParamPair) else V
        attn_logits = Q_det @ K_det.transpose(-2, -1) * scale
        if attention_mask is not None:
            attn_logits = attn_logits + attention_mask
        attn_weights = F.softmax(attn_logits, dim=-1)
        if head_mask is not None:
            attn_weights = attn_weights * head_mask
        out = attn_weights @ V_det
        return ParamPair(mean=out, var=torch.zeros_like(out))

    elif strategy == AttentionVarianceStrategy.VALUE_ONLY:
        Q_det = Q.mean if isinstance(Q, ParamPair) else Q
        K_det = K.mean if isinstance(K, ParamPair) else K
        if (config.fused_attention and head_mask is None and not (value_cov is not None and maps.attention_value_covariance)
                and can_fuse(Q_det, K_det, V.mean, V.var)):   # the same moments from two fused kernels
            return ParamPair(*fused_value_only(Q_det, K_det, V.mean, V.var, scale, attention_mask))
        attn_logits = Q_det @ K_det.transpose(-2, -1) * scale
        if attention_mask is not None:
            attn_logits = attn_logits + attention_mask
        attn_weights = F.softmax(attn_logits, dim=-1)
        if head_mask is not None:
            attn_weights = attn_weights * head_mask
        out = attn_weights @ V  # dispatches to V.__rmatmul__: var_out = attn_weights² @ V.var
        if value_cov is not None and maps.attention_value_covariance:
            # (x_kv, W_v, b_v, num_heads) — the projection inputs the caller still holds,
            # which this function's already-projected V no longer exposes.
            out = ParamPair(out.mean, out.var + value_cross_covariance(attn_weights, *value_cov))
        return out

    elif strategy == AttentionVarianceStrategy.QK_THEN_DROP:
        Q_pp = Q if isinstance(Q, ParamPair) else ParamPair(Q, torch.zeros_like(Q))
        K_pp = K if isinstance(K, ParamPair) else ParamPair(K, torch.zeros_like(K))
        attn_logits = Q_pp.__matmul__(K_pp.transpose(-2, -1)) * scale
        if attention_mask is not None:
            mask_positions = (attention_mask < -1e4).expand_as(attn_logits.var)
            attn_logits = ParamPair(
                attn_logits.mean + attention_mask,
                attn_logits.var.masked_fill(mask_positions, 0.0),
            )
        attn_weights = F.softmax(attn_logits.mean, dim=-1)
        if head_mask is not None:
            attn_weights = attn_weights * head_mask
        return attn_weights @ V

    elif strategy == AttentionVarianceStrategy.DELTA:
        Q_pp = Q if isinstance(Q, ParamPair) else ParamPair(Q, torch.zeros_like(Q))
        K_pp = K if isinstance(K, ParamPair) else ParamPair(K, torch.zeros_like(K))
        attn_logits = Q_pp.__matmul__(K_pp.transpose(-2, -1)) * scale
        if s_var_scale is not None:
            attn_logits = ParamPair(attn_logits.mean, attn_logits.var * s_var_scale)
        if attention_mask is not None:
            mask_positions = (attention_mask < -1e4).expand_as(attn_logits.var)
            attn_logits = ParamPair(
                attn_logits.mean + attention_mask,
                attn_logits.var.masked_fill(mask_positions, 0.0),
            )
        attn_mean, attn_var = _softmax_delta(attn_logits)
        if head_mask is not None:
            attn_mean = attn_mean * head_mask
            attn_var  = attn_var  * head_mask ** 2
        # out_var = Var[A] @ E[V²] + E[A]² @ Var[V]   (from Var[Σ_s A_s V_s] under independence)
        out_mean = attn_mean @ V.mean
        out_var  = torch.matmul(attn_var, V.var + V.mean ** 2) + torch.matmul(attn_mean ** 2, V.var)
        return ParamPair(out_mean, out_var)

    elif strategy == AttentionVarianceStrategy.QUERY_LIN:
        if head_mask is not None:
            raise ValueError("QUERY_LIN does not support head_mask")
        Q_pp = Q if isinstance(Q, ParamPair) else ParamPair(Q, torch.zeros_like(Q))
        if q_var_scale is not None:
            Q_pp = ParamPair(Q_pp.mean, Q_pp.var * q_var_scale)
        K_det = K.mean if isinstance(K, ParamPair) else K
        mask = attention_mask if attention_mask is not None else torch.zeros((), dtype=K_det.dtype, device=K_det.device)
        if K_det.dim() == 3:   # BEiT-3's (B*h, N, d): noisy_query_attention chunks over dim 1, so add a batch dim
            out = noisy_query_attention(Q_pp.unsqueeze(0), K_det.unsqueeze(0), V.unsqueeze(0), scale,
                mask.unsqueeze(0) if mask.dim() == 3 else mask, "lin")
            return ParamPair(out.mean.squeeze(0), out.var.squeeze(0))
        return noisy_query_attention(Q_pp, K_det, V, scale, mask, "lin")

    raise ValueError(
        f"Strategy {strategy} is not supported in attention_moments_from_qkv. "
        "Use attention_moments for SAMPLING."
    )


# ── RoPE and causal attention with an uncertain query (decoder LMs, Llama) ───────────────────────────────────────
#
# The setting is IVON-LoRA on q_proj and v_proj: Q and V carry posterior variance, and K is deterministic.
# K comes from the input mean, as in CVP's VALUE_ONLY strategy.
#
# - `rope_cvp`: RoPE on a diagonal Gaussian (exact mean and marginal variances).
# - `query_score_moments`: the exact moments of scale * q k^T for a deterministic k.
# - `noisy_query_attention`: the attention output under the maps in `QVAR_MAPS` ("delta", "lin").
#
# Both maps treat the attention map and V as independent, although both see the same noisy input.

QVAR_MAPS = ("delta", "lin")


def rope_cos_sin(positions: torch.Tensor, inv_freq: torch.Tensor, dtype: torch.dtype):
    """(cos, sin) [B, S, head_dim] from the model's own `inv_freq` buffer, as HF Llama computes them
    (float32, then cast). Taking the buffer, not rope_theta, mirrors whatever precision it was built in."""
    freqs = positions.float()[..., None] * inv_freq.float()               # [B, S, d/2]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def _swap_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((x2, x1), dim=-1)


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [B, H, S, d], cos/sin [B, S, d] -> HF apply_rotary_pos_emb on one tensor."""
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return x * cos + rotate_half(x) * sin


def rope_cvp(x: ParamPair, cos: torch.Tensor, sin: torch.Tensor) -> ParamPair:
    """Exact mean and exact marginal variances of RoPE on a diagonal-Gaussian x.

    RoPE pairs (i, i + d/2) and is linear, so the mean rotates exactly and
    Var q'_i = cos_i^2 Var q_i + sin_i^2 Var q_{i+d/2}. The map drops the within-pair covariance
    (Var q_i - Var q_{i+d/2}) cos_i sin_i that the rotation creates.
    """
    c2, s2 = cos.unsqueeze(1) ** 2, sin.unsqueeze(1) ** 2
    return ParamPair(rope(x.mean, cos, sin), x.var * c2 + _swap_half(x.var) * s2)


def query_score_moments(q: ParamPair, k: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and variance of scale * q k^T for q [B, H, Sq, d] (diagonal) and deterministic k [B, H, Sk, d].

    E s_ij = scale * m_i . k_j and Var s_ij = scale^2 * sum_d k_jd^2 Var q_id, both exact for a diagonal q.
    """
    return (q.mean @ k.transpose(-2, -1)) * scale, (q.var @ (k ** 2).transpose(-2, -1)) * scale ** 2


def noisy_query_attention(q: ParamPair, k: torch.Tensor, v: ParamPair, scale: float, mask: torch.Tensor,
        mode: str, head_chunk: int = 4) -> ParamPair:
    """softmax(scale q k^T + mask) @ v with uncertain q (post-RoPE) and v, deterministic k.

    q, v: ParamPair [B, H, S, d]; k: [B, H, S, d]; mask: additive [B, 1, Sq, Sk] (large negative = masked).

    - "delta": CVP's softmax delta mode on the score moments. It treats the scores of one query row as
        independent. The output uses Var out = Var A @ (Var V + E[V]^2) + E[A]^2 @ Var V.
    - "lin": the same first-order expansion, but in q itself, so it keeps the correlation of a row's scores.
        With kbar_i = sum_j p_ij k_j and u_ij = scale^2 sum_d (k_jd - kbar_id)^2 Var q_id:
        E A_ij = p_ij + 1/2 p_ij (u_ij - sum_l p_il u_il) and Var A_ij = p_ij^2 u_ij.
        The q part of the output variance is scale^2 sum_d M_icd^2 Var q_id, with
        M_icd = sum_j p_ij (V_jc - Vbar_ic) k_jd. "lin" sees the softmax shift invariance; "delta" cannot.
        It forms M per head chunk: B * heads * S * d^2 floats.

    Raises ValueError for an unknown mode.
    """
    mu_s, var_s = query_score_moments(q, k, scale)
    if mode == "delta":
        attn_mean, attn_var = _softmax_delta(ParamPair(mu_s + mask, var_s.masked_fill(mask < 0, 0.0)))
        return ParamPair(attn_mean @ v.mean,
            attn_var @ (v.var + v.mean ** 2) + attn_mean ** 2 @ v.var)
    if mode != "lin":
        raise ValueError(f"unknown query-variance mode {mode!r}, expected one of {QVAR_MAPS}")
    p = F.softmax(mu_s + mask, dim=-1)
    kbar = p @ k                                                           # [B, H, Sq, d]
    # u_ij = scale^2 [ sum_d k_jd^2 vq_id - 2 sum_d k_jd kbar_id vq_id + sum_d kbar_id^2 vq_id ]
    u = (var_s - 2 * scale ** 2 * ((q.var * kbar) @ k.transpose(-2, -1))
        + scale ** 2 * (q.var * kbar ** 2).sum(-1, keepdim=True)).clamp(min=0)
    attn_mean = p + 0.5 * p * (u - (p * u).sum(-1, keepdim=True))
    attn_var = p ** 2 * u
    out_mean = attn_mean @ v.mean
    vbar = p @ v.mean
    q_part = torch.empty_like(out_mean)
    for h0 in range(0, p.shape[1], head_chunk):
        hs = slice(h0, h0 + head_chunk)
        vk = v.mean[:, hs].unsqueeze(-1) * k[:, hs].unsqueeze(-2)          # [B, h, Sk, dv, dk]
        B, h, S, dv, dk = vk.shape
        M = (p[:, hs] @ vk.reshape(B, h, S, dv * dk)).view(B, h, -1, dv, dk) \
            - vbar[:, hs].unsqueeze(-1) * kbar[:, hs].unsqueeze(-2)
        q_part[:, hs] = scale ** 2 * (M ** 2 * q.var[:, hs].unsqueeze(-2)).sum(-1)
    return ParamPair(out_mean, q_part + (attn_mean ** 2 + attn_var) @ v.var)
