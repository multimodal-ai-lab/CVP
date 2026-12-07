"""The CVP layers of the HF ViT that the converter (cvp.pipeline.convert_hf) builds its twin from: the embeddings and
the attention."""
import torch
from torch import nn
from transformers import ViTConfig
from transformers.models.vit.modeling_vit import (
    ViTEmbeddings,
    ViTPatchEmbeddings,
)

from cvp.models.cvp.attention import attention_moments, output_projection
from cvp.models.cvp.config import MapMixin, config as cvp_config
from cvp.models.cvp.linear import Conv2dCVP, LinearLayerCVP
from cvp.models.cvp.pair import ParamPair


class ViTPatchEmbeddingsCVP(ViTPatchEmbeddings):
    def __init__(self, config: ViTConfig):
        super().__init__(config)
        self.projection = Conv2dCVP.from_cnn(self.projection)

    def forward(self, pixel_values: torch.Tensor, interpolate_pos_encoding: bool = False) -> ParamPair:
        _batch_size, num_channels, height, width = pixel_values.shape
        if num_channels != self.num_channels:
            raise ValueError(
                "Make sure that the channel dimension of the pixel values match with the one set in the"
                f" configuration. Expected {self.num_channels} but got {num_channels}."
            )
        if not interpolate_pos_encoding and (height != self.image_size[0] or width != self.image_size[1]):
            raise ValueError(
                f"Input image size ({height}*{width}) doesn't match model"
                f" ({self.image_size[0]}*{self.image_size[1]})."
            )
        x = ParamPair.from_mean(pixel_values)
        x = self.projection(x)
        return ParamPair(x.mean.flatten(2).transpose(1, 2), x.var.flatten(2).transpose(1, 2))


class ViTEmbeddingsCVP(ViTEmbeddings):
    def __init__(self, config: ViTConfig, use_mask_token: bool = False):
        super().__init__(config, use_mask_token)
        self.patch_embeddings = ViTPatchEmbeddingsCVP(config)
        self.cls_token_var = nn.Parameter(torch.zeros_like(self.cls_token), requires_grad=False)
        self.position_embeddings_var = nn.Parameter(torch.zeros_like(self.position_embeddings), requires_grad=False)

    def forward(
        self,
        pixel_values: torch.Tensor,
        bool_masked_pos: torch.BoolTensor | None = None,
        interpolate_pos_encoding: bool = False,
    ) -> ParamPair:
        batch_size, _num_channels, height, width = pixel_values.shape
        embeddings = self.patch_embeddings(pixel_values, interpolate_pos_encoding=interpolate_pos_encoding)

        if bool_masked_pos is not None:
            seq_length = embeddings.mean.shape[1]
            mask_tokens = self.mask_token.expand(batch_size, seq_length, -1)
            mask = bool_masked_pos.unsqueeze(-1).type_as(mask_tokens)
            embeddings = ParamPair(
                embeddings.mean * (1.0 - mask) + mask_tokens * mask,
                embeddings.var * (1.0 - mask),
            )

        if cvp_config.mean_forward_mode:
            cls_m = self.cls_token.expand(batch_size, -1, -1)
            cls_v = torch.zeros_like(cls_m)
        else:
            cls_m = self.cls_token.expand(batch_size, -1, -1)
            cls_v = self.cls_token_var.expand(batch_size, -1, -1)
        embeddings = ParamPair(
            torch.cat([cls_m, embeddings.mean], dim=1),
            torch.cat([cls_v, embeddings.var], dim=1),
        )

        if interpolate_pos_encoding:
            # Variance for interpolated position encodings not propagated (non-standard image sizes only)
            pos_enc = self.interpolate_pos_encoding(embeddings.mean, height, width)
            embeddings = embeddings + pos_enc
        elif cvp_config.mean_forward_mode:
            embeddings = embeddings + self.position_embeddings
        else:
            embeddings = ParamPair(embeddings.mean + self.position_embeddings, embeddings.var + self.position_embeddings_var)

        return self.dropout(embeddings)


class ViTAttentionCVP(MapMixin, nn.Module):
    """v5 merged ViTSelfAttention + ViTSelfOutput into one ViTAttention holding
    q_proj/k_proj/v_proj/o_proj, so the CVP attention is now a single module too.
    The propagation itself is unchanged: attention_moments over the three ParamPairs,
    then the output projection."""
    MAP_KIND = "attn"

    def __init__(self, config: ViTConfig) -> None:
        super().__init__()
        self.config = config
        self.num_attention_heads = config.num_attention_heads
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.scaling = self.head_dim**-0.5
        inner = config.num_attention_heads * self.head_dim
        self.q_proj = LinearLayerCVP(config.hidden_size, inner, bias=config.qkv_bias)
        self.k_proj = LinearLayerCVP(config.hidden_size, inner, bias=config.qkv_bias)
        self.v_proj = LinearLayerCVP(config.hidden_size, inner, bias=config.qkv_bias)
        self.o_proj = LinearLayerCVP(inner, config.hidden_size, bias=getattr(config, "o_proj_bias", True))
        self.config._attn_implementation = "eager"

    def forward(self, hidden_states, head_mask=None, attn_temp=None, q_var_scale=None, s_var_scale=None):
        context_layer = attention_moments(
            x_q=hidden_states, x_kv=hidden_states,
            W_q=ParamPair(self.q_proj.weight, self.q_proj.weight_var),
            b_q=ParamPair(self.q_proj.bias, self.q_proj.bias_var),
            W_k=ParamPair(self.k_proj.weight, self.k_proj.weight_var),
            b_k=ParamPair(self.k_proj.bias, self.k_proj.bias_var),
            W_v=ParamPair(self.v_proj.weight, self.v_proj.weight_var),
            b_v=ParamPair(self.v_proj.bias, self.v_proj.bias_var),
            num_heads=self.num_attention_heads,
            scale=self.scaling,
            head_mask=head_mask,
            strategy=self.maps.attention_strategy,
            attn_temp=attn_temp,
            q_var_scale=q_var_scale,
            s_var_scale=s_var_scale,
            maps=self.maps,
        )
        return output_projection(context_layer, self.o_proj, self.maps)
