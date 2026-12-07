"""CVP layers of the HF ViLT: the embeddings (text, patches, modality types; ViltEmbeddingsCVP) and the attention
(ViltAttentionCVP). convert_hf.hf_vlm builds the ViLT twin from them and the generic layers.
"""
import math

import torch
from torch import nn
from transformers import ViltConfig
from transformers.models.vilt.modeling_vilt import ViltAttention, ViltSelfAttention, ViltSelfOutput

from cvp.models.cvp.attention import attention_moments, output_projection
from cvp.models.cvp.config import MapMixin, config as cvp_config
from cvp.models.cvp.linear import Conv2dCVP, EmbeddingCVP, LinearLayerCVP
from cvp.models.cvp.norms import LayerNormCVP
from cvp.models.cvp.pair import ParamPair
from cvp.models.twins.vilt_fast_embed import visual_embed_fast


class TextEmbeddingsCVP(nn.Module):
    """moment-map version of text embeddings with learnable variance in embeddings."""

    def __init__(self, config: ViltConfig):
        super().__init__()
        from transformers.models.vilt.modeling_vilt import TextEmbeddings

        # Create original embeddings to copy weights from
        original = TextEmbeddings(config)

        # Convert to moment-map versions
        self.word_embeddings = EmbeddingCVP.from_embedding(original.word_embeddings)
        self.position_embeddings = EmbeddingCVP.from_embedding(original.position_embeddings)
        self.token_type_embeddings = EmbeddingCVP.from_embedding(original.token_type_embeddings)

        self.LayerNorm = LayerNormCVP.from_layernorm(original.LayerNorm)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        # Copy buffer registrations
        self.position_embedding_type = getattr(config, "position_embedding_type", "absolute")
        self.register_buffer(
            "position_ids", torch.arange(config.max_position_embeddings).expand((1, -1)), persistent=False
        )
        self.register_buffer(
            "token_type_ids", torch.zeros(self.position_ids.size(), dtype=torch.long), persistent=False
        )

    def forward(self, input_ids=None, token_type_ids=None, position_ids=None, inputs_embeds=None) -> ParamPair:
        if input_ids is not None:
            input_shape = input_ids.size()
        else:
            input_shape = inputs_embeds.mean.size()[:-1]

        seq_length = input_shape[1]

        if position_ids is None:
            position_ids = self.position_ids[:, :seq_length]

        if token_type_ids is None:
            if hasattr(self, "token_type_ids"):
                buffered_token_type_ids = self.token_type_ids[:, :seq_length]
                buffered_token_type_ids_expanded = buffered_token_type_ids.expand(input_shape[0], seq_length)
                token_type_ids = buffered_token_type_ids_expanded
            else:
                token_type_ids = torch.zeros(input_shape, dtype=torch.long, device=self.position_ids.device)

        if inputs_embeds is None:
            inputs_embeds = self.word_embeddings(input_ids)
        token_type_embeddings = self.token_type_embeddings(token_type_ids)

        embeddings = inputs_embeds + token_type_embeddings
        if self.position_embedding_type == "absolute":
            position_embeddings = self.position_embeddings(position_ids)
            embeddings = embeddings + position_embeddings

        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)

        return embeddings


class ViltPatchEmbeddingsCVP(nn.Module):
    """moment-map version of patch embeddings with variance-aware Conv2d."""

    def __init__(self, config: ViltConfig):
        super().__init__()
        from transformers.models.vilt.modeling_vilt import ViltPatchEmbeddings

        # Create original to copy structure
        original = ViltPatchEmbeddings(config)

        self.image_size = original.image_size
        self.patch_size = original.patch_size
        self.num_channels = original.num_channels
        self.num_patches = original.num_patches

        # Convert projection to moment-map version
        self.projection = Conv2dCVP.from_cnn(original.projection)

    def forward(self, pixel_values) -> ParamPair:
        # Convert pixel_values to ParamPair if needed
        if not isinstance(pixel_values, ParamPair):
            pixel_values = ParamPair.from_mean(pixel_values)

        embeddings = self.projection(pixel_values)
        return embeddings


class ViltEmbeddingsCVP(nn.Module):
    """moment-map version of ViltEmbeddings with variance propagation throughout."""

    def __init__(self, config: ViltConfig):
        super().__init__()

        # Text embeddings - moment-map version
        self.text_embeddings = TextEmbeddingsCVP(config)

        # Patch embeddings - moment-map version
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size))
        self.cls_token_var = nn.Parameter(torch.zeros(1, 1, config.hidden_size), requires_grad=False)

        self.patch_embeddings = ViltPatchEmbeddingsCVP(config)
        num_patches = self.patch_embeddings.num_patches

        # Position embeddings as ParamPair (mean + variance)
        self.position_embeddings = nn.Parameter(torch.zeros(1, num_patches + 1, config.hidden_size))
        self.position_embeddings_var = nn.Parameter(torch.zeros(1, num_patches + 1, config.hidden_size), requires_grad=False)

        # Modality type embeddings - moment-map version
        self.token_type_embeddings = EmbeddingCVP(
            num_embeddings=config.modality_type_vocab_size,
            embedding_dim=config.hidden_size,
        )

        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.config = config

    def visual_embed(self, pixel_values, pixel_mask, max_image_length=200):
        """Visual embedding with variance propagation — the sync-free, static-shape implementation
        (vilt_fast_embed.py): same tokens as the reference below, one Dynamo graph, no host syncs."""
        return visual_embed_fast(self, pixel_values, pixel_mask, max_image_length)

    @torch.compiler.disable
    def visual_embed_reference(self, pixel_values, pixel_mask, max_image_length=200):
        """The original host-bound implementation (nonzero / per-image loops), kept as the parity
        reference for visual_embed; compiler-disabled because it cannot be traced."""
        _, _, _ph, _pw = self.patch_embeddings.projection.weight.shape

        # Get patch embeddings as ParamPair
        x = self.patch_embeddings(pixel_values)

        # Mask processing (same as original)
        x_mask = pixel_mask[:, None, :, :].float()
        x_mask = nn.functional.interpolate(x_mask, size=(x.mean.shape[2], x.mean.shape[3])).long()
        x_h = x_mask[:, 0].sum(dim=1)[:, 0]
        x_w = x_mask[:, 0].sum(dim=2)[:, 0]

        batch_size, num_channels, height, width = x.mean.shape
        patch_dim = self.config.image_size // self.config.patch_size

        # Precompute cls_token and position_embeddings: means only in mean_forward_mode, mean+var analytically otherwise
        if cvp_config.mean_forward_mode:
            cls_token = self.cls_token
            cls_token_var = torch.zeros_like(cls_token)
            position_embeddings = self.position_embeddings
            position_embeddings_var = torch.zeros_like(position_embeddings)
        else:
            cls_token = self.cls_token
            cls_token_var = self.cls_token_var
            position_embeddings = self.position_embeddings
            position_embeddings_var = self.position_embeddings_var

        # Position embeddings (mean + variance)
        spatial_pos_mean = position_embeddings[:, 1:, :].transpose(1, 2).view(1, num_channels, patch_dim, patch_dim)

        pos_embed_mean = torch.cat(
            [
                nn.functional.pad(
                    nn.functional.interpolate(
                        spatial_pos_mean,
                        size=(h, w),
                        mode="bilinear",
                        align_corners=True,
                    ),
                    (0, width - w, 0, height - h),
                )
                for h, w in zip(x_h, x_w)
            ],
            dim=0,
        )

        spatial_pos_var = position_embeddings_var[:, 1:, :].transpose(1, 2).view(1, num_channels, patch_dim, patch_dim)
        pos_embed_var = torch.cat(
            [
                nn.functional.pad(
                    nn.functional.interpolate(
                        spatial_pos_var,
                        size=(h, w),
                        mode="bilinear",
                        align_corners=True,
                    ),
                    (0, width - w, 0, height - h),
                )
                for h, w in zip(x_h, x_w)
            ],
            dim=0,
        )

        pos_embed_mean = pos_embed_mean.flatten(2).transpose(1, 2)
        if pos_embed_var is not None:
            pos_embed_var = pos_embed_var.flatten(2).transpose(1, 2)
        x_mean = x.mean.flatten(2).transpose(1, 2)
        x_var = x.var.flatten(2).transpose(1, 2)

        # Patch index and masking (same as original)
        from transformers.pytorch_utils import meshgrid
        patch_index = torch.stack(
            meshgrid(torch.arange(x_mask.shape[-2]), torch.arange(x_mask.shape[-1]), indexing="ij"), dim=-1
        ).to(device=x_mask.device)
        patch_index = patch_index[None, None, :, :, :]
        patch_index = patch_index.expand(x_mask.shape[0], x_mask.shape[1], -1, -1, -1)
        patch_index = patch_index.flatten(1, 3)
        x_mask = x_mask.flatten(1)

        # Fixed target for static compilation: always pad/select to exactly this many image patches.
        # config.max_image_length may be -1 (unconstrained), so we hardcode the cap here.
        # 256 covers the validation-set maximum (19×12 = 228 patches for a 608×384 image after
        # shortest_edge=384 resize) with a small margin, keeping the combined sequence static at
        # 32 text + 1 visual-CLS + 256 patches = 289 tokens.
        target_patches = 256

        effective_resolution = x_h * x_w
        if max_image_length < 0 or max_image_length is None or not isinstance(max_image_length, int):
            max_image_length = effective_resolution.max()
        else:
            max_image_length = min(effective_resolution.max(), max_image_length)
        # Always cap selection to target_patches, so the padding below reaches exactly target_patches image tokens.
        max_image_length = min(max_image_length, target_patches)

        valid_idx = x_mask.nonzero(as_tuple=False)
        non_valid_idx = (1 - x_mask).nonzero(as_tuple=False)
        unique_rows = valid_idx[:, 0].unique()
        valid_row_idx = [valid_idx[valid_idx[:, 0] == u] for u in unique_rows]
        non_valid_row_idx = [non_valid_idx[non_valid_idx[:, 0] == u] for u in unique_rows]

        valid_nums = [v.size(0) for v in valid_row_idx]
        non_valid_nums = [v.size(0) for v in non_valid_row_idx]
        pad_nums = [max_image_length - v for v in valid_nums]

        select = []
        for i, (v, nv, p) in enumerate(zip(valid_nums, non_valid_nums, pad_nums)):
            if p <= 0:
                # evenly spaced valid patches (HF ViLT draws them at random): deterministic, no spatial bias
                valid_choice = torch.linspace(0, v - 1, max_image_length, device=valid_row_idx[i].device).long()
                select.append(valid_row_idx[i][valid_choice])
            else:
                # every valid patch, plus evenly spaced padding patches (HF ViLT draws them at random)
                if nv > 0:
                    # Uniformly sample padding patches if needed
                    pad_choice = torch.linspace(0, nv - 1, p, device=non_valid_row_idx[i].device).long()
                    select.append(torch.cat([valid_row_idx[i], non_valid_row_idx[i][pad_choice]], dim=0))
                else:
                    # Edge case: no non-valid patches available, just use valid ones
                    select.append(valid_row_idx[i])

        select = torch.cat(select, dim=0)
        x_mean = x_mean[select[:, 0], select[:, 1]].view(batch_size, -1, num_channels)
        x_mask = x_mask[select[:, 0], select[:, 1]].view(batch_size, -1)
        patch_index = patch_index[select[:, 0], select[:, 1]].view(batch_size, -1, 2)
        pos_embed_mean = pos_embed_mean[select[:, 0], select[:, 1]].view(batch_size, -1, num_channels)

        # Handle variance
        x_var = x_var[select[:, 0], select[:, 1]].view(batch_size, -1, num_channels)
        pos_embed_var = pos_embed_var[select[:, 0], select[:, 1]].view(batch_size, -1, num_channels)

        # Add CLS token with variance
        cls_tokens_mean = cls_token.expand(batch_size, -1, -1)
        x_mean = torch.cat((cls_tokens_mean, x_mean), dim=1)

        cls_tokens_var = cls_token_var.expand(batch_size, -1, -1)
        x_var = torch.cat((cls_tokens_var, x_var), dim=1)

        # Add position embeddings
        pos_embed_mean = torch.cat(
            (position_embeddings[:, 0, :][:, None, :].expand(batch_size, -1, -1), pos_embed_mean), dim=1
        )

        pos_embed_var = torch.cat(
            (position_embeddings_var[:, 0, :][:, None, :].expand(batch_size, -1, -1), pos_embed_var), dim=1
        )

        # Combine as ParamPair (variance adds for independent components)
        x = ParamPair(x_mean + pos_embed_mean, x_var + pos_embed_var)
        x = self.dropout(x)

        x_mask = torch.cat([torch.ones(x_mask.shape[0], 1).to(x_mask), x_mask], dim=1)

        # Pad to exactly target_patches image tokens so sequence length is constant across batches.
        # Appended tokens are zeros (dummy) and masked out (mask=0).
        n_patches = x.mean.shape[1] - 1  # excludes CLS
        pad_len = target_patches - n_patches
        if pad_len > 0:
            pad_mean = x.mean.new_zeros(batch_size, pad_len, num_channels)
            pad_var = x.var.new_zeros(batch_size, pad_len, num_channels)
            x = ParamPair(
                torch.cat([x.mean, pad_mean], dim=1),
                torch.cat([x.var, pad_var], dim=1),
            )
            x_mask = torch.cat([x_mask, x_mask.new_zeros(batch_size, pad_len)], dim=1)

        return x, x_mask, (patch_index, (height, width))

    def forward(
        self,
        input_ids,
        attention_mask,
        token_type_ids,
        pixel_values,
        pixel_mask,
        inputs_embeds,
        image_embeds,
        image_token_type_idx=1,
    ):
        # PART 1: text embeddings (returns ParamPair)
        text_embeds = self.text_embeddings(
            input_ids=input_ids, token_type_ids=token_type_ids, inputs_embeds=inputs_embeds
        )

        # PART 2: patch embeddings (with interpolated position encodings, returns ParamPair)
        if image_embeds is None:
            image_embeds, image_masks, _patch_index = self.visual_embed(
                pixel_values, pixel_mask, max_image_length=self.config.max_image_length
            )
        else:
            # If image_embeds provided but not as ParamPair, convert
            if not isinstance(image_embeds, ParamPair):
                image_embeds = ParamPair.from_mean(image_embeds)
            image_masks = pixel_mask.flatten(1)

        # PART 3: add modality type embeddings
        if image_token_type_idx is None:
            image_token_type_idx = 1

        text_embeds = text_embeds + self.token_type_embeddings(
            torch.zeros_like(attention_mask, dtype=torch.long, device=text_embeds.mean.device)
        )
        image_embeds = image_embeds + self.token_type_embeddings(
            torch.full_like(image_masks, image_token_type_idx, dtype=torch.long, device=text_embeds.mean.device)
        )

        # PART 4: concatenate (both are ParamPair)
        embeddings = ParamPair.cat([text_embeds, image_embeds], dim=1)
        masks = torch.cat([attention_mask, image_masks], dim=1)

        return embeddings, masks


class SelfAttentionCVP(MapMixin, ViltSelfAttention):
    MAP_KIND = "attn"

    def __init__(self, config: ViltConfig):
        super().__init__(config)

        self.query = LinearLayerCVP.from_linear(self.query)
        self.key = LinearLayerCVP.from_linear(self.key)
        self.value = LinearLayerCVP.from_linear(self.value)

        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)

    def forward(self, hidden_states, attention_mask=None, head_mask=None, output_attentions=False, attn_temp=None,
            q_var_scale=None, s_var_scale=None):
        scale = 1.0 / math.sqrt(self.attention_head_size)
        context_layer = attention_moments(
            x_q=hidden_states, x_kv=hidden_states,
            W_q=ParamPair(self.query.weight, self.query.weight_var),
            b_q=ParamPair(self.query.bias, self.query.bias_var),
            W_k=ParamPair(self.key.weight, self.key.weight_var),
            b_k=ParamPair(self.key.bias, self.key.bias_var),
            W_v=ParamPair(self.value.weight, self.value.weight_var),
            b_v=ParamPair(self.value.bias, self.value.bias_var),
            num_heads=self.num_attention_heads,
            scale=scale,
            attention_mask=attention_mask,
            head_mask=head_mask,
            strategy=self.maps.attention_strategy,
            attn_temp=attn_temp,
            q_var_scale=q_var_scale,
            s_var_scale=s_var_scale,
            maps=self.maps,
        )
        return (context_layer, None) if output_attentions else (context_layer,)


class ViltSelfOutputCVP(ViltSelfOutput):
    def __init__(self, config: ViltConfig):
        super().__init__(config)
        self.dense = LinearLayerCVP.from_linear(self.dense)


class ViltAttentionCVP(ViltAttention):
    def __init__(self, config: ViltConfig):
        super().__init__(config)

        self.attention = SelfAttentionCVP(config)
        self.output = ViltSelfOutputCVP(config)

    def forward(self, hidden_states, attention_mask=None, head_mask=None, output_attentions=False, attn_temp=None,
            q_var_scale=None, s_var_scale=None):
        self_outputs = self.attention(hidden_states, attention_mask, head_mask, output_attentions, attn_temp=attn_temp,
            q_var_scale=q_var_scale, s_var_scale=s_var_scale)
        # the output projection (ViltSelfOutput: dense, then dropout, the identity at inference); output_projection
        # skips the zero context variance of DETERMINISTIC attention (an exact FLOP count)
        attention_output = output_projection(self_outputs[0], self.output.dense, self.attention.maps)
        return (attention_output,) + self_outputs[1:]
