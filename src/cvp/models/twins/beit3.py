"""CVP layers of the HF BEiT-3: the multiway projections and LayerNorms, the position and vision embeddings and the
multiway attention (Beit3MultiheadAttentionCVP). convert_hf.hf_vlm builds the BEiT-3 twins from them and the generic
layers.
"""

import torch
from torch import nn
from transformers.models.beit3.configuration_beit3 import Beit3Config
from transformers.models.beit3.modeling_beit3 import (
    Beit3AttentionLinearProjection,
    Beit3LayerNorm,
    Beit3MultiheadAttention,
    Beit3PositionEmbeddings,
    Beit3VisionEmbedding,
)

from cvp.models.cvp.attention import attention_moments_from_qkv, multiway_score_moments, probit_correct
from cvp.models.cvp.config import AttentionVarianceStrategy, MapMixin, config as cvp_config
from cvp.models.cvp.linear import Conv2dCVP, EmbeddingCVP, LinearLayerCVP
from cvp.models.cvp.norms import LayerNormCVP
from cvp.models.cvp.pair import ParamPair


class Beit3AttentionLinearProjectionCVP(Beit3AttentionLinearProjection):
    def __init__(self, config: Beit3Config):
        super().__init__(config)
        self.text = LinearLayerCVP.from_linear(self.text)
        self.image = LinearLayerCVP.from_linear(self.image)


class Beit3LayerNormCVP(Beit3LayerNorm):
    def __init__(self, config: Beit3Config):
        super().__init__(config)
        self.text = LayerNormCVP.from_layernorm(self.text)
        self.image = LayerNormCVP.from_layernorm(self.image)


class Beit3PositionEmbeddingsCVP(Beit3PositionEmbeddings):
    def __init__(self, config: Beit3Config):
        super().__init__(config)
        self.image = EmbeddingCVP.from_embedding(self.image)
        self.text = EmbeddingCVP.from_embedding(self.text)


class Beit3VisionEmbeddingCVP(Beit3VisionEmbedding):
    def __init__(self, config: Beit3Config):
        super().__init__(config)
        self.projection = Conv2dCVP.from_cnn(self.projection)
        self.mask_token_var = nn.Parameter(torch.zeros_like(self.mask_token), requires_grad=False)
        self.cls_token_var = nn.Parameter(torch.zeros_like(self.cls_token), requires_grad=False)
        self.config = config

    def forward(self, hidden_states: torch.Tensor, masked_position: bool | None = None) -> ParamPair:
        # Convert input to ParamPair if needed (pixel_values should be deterministic)
        if not isinstance(hidden_states, ParamPair):
            hidden_states = ParamPair.from_mean(hidden_states)

        # Conv2dCVP returns ParamPair
        hidden_states = self.projection(hidden_states).flatten(2).transpose(1, 2)

        batch_size, seq_len, _ = hidden_states.shape

        if masked_position is not None:
            if cvp_config.mean_forward_mode:
                mask_token = ParamPair(mean=self.mask_token, var=torch.zeros_like(self.mask_token))
            else:
                mask_token = ParamPair(mean=self.mask_token, var=self.mask_token_var)
            mask_token = mask_token.expand(batch_size, seq_len, -1)
            mask_position = masked_position.unsqueeze(-1).type_as(mask_token.mean)
            hidden_states = hidden_states * (1 - mask_position) + mask_token * mask_position

        if cvp_config.mean_forward_mode:
            cls_token = ParamPair(mean=self.cls_token, var=torch.zeros_like(self.cls_token))
        else:
            cls_token = ParamPair(mean=self.cls_token, var=self.cls_token_var)
        cls_tokens = cls_token.expand(batch_size, -1, -1)
        hidden_states = ParamPair.cat([cls_tokens, hidden_states], dim=1)

        return hidden_states


class Beit3MultiheadAttentionCVP(MapMixin, Beit3MultiheadAttention):
    MAP_KIND = "attn"

    def __init__(self, config: Beit3Config):
        super().__init__(config)
        # Q and K are moment-map projections, so their variance is available to the score maps
        self.query_proj = Beit3AttentionLinearProjectionCVP(config)
        self.key_proj = Beit3AttentionLinearProjectionCVP(config)
        self.value_proj = Beit3AttentionLinearProjectionCVP(config)
        self.out_proj = Beit3AttentionLinearProjectionCVP(config)
        if self.inner_attn_ln is not None:
            self.inner_attn_ln = Beit3LayerNormCVP(config)

    def forward(
        self,
        query,
        key,
        value,
        past_key_values=None,
        attention_mask=None,
        image_text_attention_mask=None,
        multiway_split_position=-1,
        output_attentions=None,
        q_mat=None,
        k_mat=None,
        v_mat=None,
        q_dot_k=None,
        attn_temp=None,
        q_var_scale=None,
    ):
        query_mean = query.mean if isinstance(query, ParamPair) else query
        key_mean = key.mean if isinstance(key, ParamPair) else key
        batch_size, target_length, embed_dim = query_mean.size()
        _, src_len, _ = key_mean.size()

        strategy = self.maps.attention_strategy

        # Q/K inputs: means-only for VALUE_ONLY, full ParamPair otherwise
        if strategy == AttentionVarianceStrategy.VALUE_ONLY:
            q_in = ParamPair(query_mean, torch.zeros_like(query_mean))
            k_in = ParamPair(key_mean, torch.zeros_like(key_mean))
        else:
            q_in = query if isinstance(query, ParamPair) else ParamPair.from_mean(query)
            k_in = key if isinstance(key, ParamPair) else ParamPair.from_mean(key)

        # Multiway projections — BEiT-3 specific; scaling applied to Q (not to scores)
        def _proj_reshape(proj_out, B, N):
            return (proj_out
                    .view(B, N, self.num_heads, self.head_dim)
                    .transpose(1, 2)
                    .reshape(B * self.num_heads, N, self.head_dim))

        if strategy == AttentionVarianceStrategy.SCORE_PROBIT:
            # The closed-form score moments need the token moments and the projection weights, not the projected Q/K
            # (as attention_moments): one block per (query, key) modality of the multiway split.
            if past_key_values is not None or q_var_scale is not None:
                raise ValueError("SCORE_PROBIT: no KV cache and no q_var_scale on BEiT-3")

            def _wb(proj):
                return {m: (ParamPair(lin.weight, lin.weight_var),
                    ParamPair(lin.bias, lin.bias_var) if lin.bias is not None else None)
                    for m, lin in (("image", proj.image), ("text", proj.text))}

            mu_S, var_S = multiway_score_moments(q_in, k_in, _wb(self.query_proj), _wb(self.key_proj),
                multiway_split_position, self.num_heads, self.scaling, tier=self.maps.attention_score_tier,
                diag_correction=self.maps.attention_score_diag_correction, self_attention=query is key)
            if attn_temp is not None:   # attn_temp divides the projected Q: the score row, its variance by the square
                at = attn_temp.unsqueeze(1) if isinstance(attn_temp, torch.Tensor) else attn_temp
                mu_S, var_S = mu_S / at, var_S / (at ** 2)
            mu_S = mu_S.reshape(batch_size * self.num_heads, target_length, src_len)
            var_S = var_S.reshape(batch_size * self.num_heads, target_length, src_len)
            q = k = None
        else:
            # Project Q and apply attn_temp post-projection (before reshape so (B,N,1) broadcasts correctly)
            q_proj = self.query_proj(q_in, split_position=multiway_split_position) * self.scaling
            if attn_temp is not None:
                q_proj = ParamPair(q_proj.mean / attn_temp, q_proj.var)
            q = _proj_reshape(q_proj, batch_size, target_length)
            k = _proj_reshape(
                self.key_proj(k_in, split_position=multiway_split_position),
                batch_size, src_len,
            )
        v = _proj_reshape(
            self.value_proj(value, split_position=multiway_split_position),
            batch_size, src_len,
        )

        # For VALUE_ONLY, extract mean-only Q/K after projection (weight variance may have
        # propagated; discard it so attention weights are fully deterministic)
        if strategy == AttentionVarianceStrategy.VALUE_ONLY:
            q = q.mean if isinstance(q, ParamPair) else q
            k = k.mean if isinstance(k, ParamPair) else k

        # KV cache (used during generation, not standard evaluation)
        if past_key_values is not None:
            prev_key = past_key_values[0].view(batch_size * self.num_heads, -1, self.head_dim)
            prev_value = past_key_values[1].view(batch_size * self.num_heads, -1, self.head_dim)
            k = torch.cat([prev_key, k], dim=1) if not isinstance(k, ParamPair) else ParamPair.cat([ParamPair.from_mean(prev_key), k], dim=1)
            v = ParamPair(torch.cat([prev_value, v.mean], dim=1), torch.cat([torch.zeros_like(prev_value), v.var], dim=1))
            src_len = k.shape[1] if not isinstance(k, ParamPair) else k.mean.shape[1]
            past_key_values[0] = (k if not isinstance(k, ParamPair) else k.mean).view(batch_size, self.num_heads, -1, self.head_dim)
            past_key_values[1] = v.mean.view(batch_size, self.num_heads, -1, self.head_dim)

        # Build additive attention mask in (B*h, N_q, N_kv) format
        combined_mask = None
        if image_text_attention_mask is not None:
            combined_mask = image_text_attention_mask.unsqueeze(0)  # preserve original broadcast shape
        if attention_mask is not None:
            ref = v.mean
            # BEiT-3: mask is 0=attend, 1=ignore — convert to additive -1e8 at ignored positions
            inv = (1 - attention_mask.type_as(ref)).bool()  # (B, N_kv)
            additive = (
                inv.unsqueeze(1).unsqueeze(2).float() * -1e8  # (B, 1, 1, N_kv)
            ).expand(
                batch_size, self.num_heads, target_length, src_len,
            ).reshape(batch_size * self.num_heads, target_length, src_len)
            combined_mask = combined_mask + additive if combined_mask is not None else additive

        if strategy == AttentionVarianceStrategy.SCORE_PROBIT:
            if combined_mask is not None:
                var_S = var_S.masked_fill((combined_mask < -1e4).expand_as(var_S), 0.0)
                mu_S = mu_S + combined_mask
            attn = probit_correct(mu_S, var_S) @ v   # value-only downstream variance, as VALUE_ONLY on BEiT-3
        else:
            # Core attention via unified function (scale=1.0 because scaling was applied to Q above)
            attn = attention_moments_from_qkv(
                Q=q, K=k, V=v,
                scale=1.0,
                attention_mask=combined_mask,
                strategy=strategy,
                q_var_scale=q_var_scale,
                maps=self.maps,
            )
        # (B*h, N_q, head_dim) → (B, N_q, D)
        attn = attn.transpose(0, 1).reshape(target_length, batch_size, embed_dim).transpose(0, 1)

        if self.inner_attn_ln is not None:
            attn = self.inner_attn_ln(attn, split_position=multiway_split_position)

        attn = self.out_proj(attn, split_position=multiway_split_position)

        return (attn, None) if output_attentions else (attn,)
