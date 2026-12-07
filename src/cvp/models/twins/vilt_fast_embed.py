"""A sync-free, static-shape ``ViltEmbeddingsCVP.visual_embed`` on ParamPairs: `visual_embed_fast`.

The reference (``ViltEmbeddingsCVP.visual_embed_reference``) is host-bound and compiler-disabled: about 600
stream syncs per step. This version gives the same tokens with no syncs:

- Selection: one ``argsort`` puts every valid patch first in raster order, then masked padding patches.
- Position embeddings: one batched ``F.grid_sample`` (``align_corners=True``) resizes the position grid per image.
- Static sequence: exactly ``TARGET_PATCHES`` image tokens after the CLS, zero-padded and masked.

The valid tokens, the mask and the outputs agree with the reference to floating-point tolerance.
"""
import torch
import torch.nn.functional as F

from cvp.models.cvp.config import config as cvp_config
from cvp.models.cvp.pair import ParamPair

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS
# ══════════════════════════════════════════════════════════════════════════════

TARGET_PATCHES = 256   # image tokens after the CLS; matches vilt.py (32 text + 1 + 256 = 289 tokens)

# ══════════════════════════════════════════════════════════════════════════════

def _resize_pos_grid(spatial: torch.Tensor, x_h: torch.Tensor, x_w: torch.Tensor,
        height: int, width: int) -> torch.Tensor:
    """Bilinear (align_corners=True) resize of the [1, C, P, P] position grid to (x_h[i], x_w[i])
    for every image i, written onto a [B, C, height, width] canvas — batched, no host sync.
    Canvas cells beyond an image's (h, w) hold clamped samples; they are masked downstream."""
    batch_size = x_h.shape[0]
    device = spatial.device
    rows = torch.arange(height, device=device, dtype=torch.float32)
    cols = torch.arange(width, device=device, dtype=torch.float32)
    h = x_h.to(torch.float32).clamp_min(1.0)
    w = x_w.to(torch.float32).clamp_min(1.0)
    # align_corners=True: output index i of an h-long axis samples input coordinate i/(h-1) in [0, 1]
    # -> normalised grid coordinate 2*i/(h-1) - 1. h == 1 samples the first row (torch convention).
    gy = torch.where(h[:, None] > 1, 2.0 * rows[None, :] / (h[:, None] - 1.0).clamp_min(1.0) - 1.0,
        torch.full_like(rows[None, :].expand(batch_size, -1), -1.0)).clamp(-1.0, 1.0)      # [B, height]
    gx = torch.where(w[:, None] > 1, 2.0 * cols[None, :] / (w[:, None] - 1.0).clamp_min(1.0) - 1.0,
        torch.full_like(cols[None, :].expand(batch_size, -1), -1.0)).clamp(-1.0, 1.0)      # [B, width]
    grid = torch.stack((gx[:, None, :].expand(-1, height, -1), gy[:, :, None].expand(-1, -1, width)), dim=-1)
    return F.grid_sample(spatial.expand(batch_size, -1, -1, -1).to(torch.float32), grid,
        mode="bilinear", padding_mode="border", align_corners=True).to(spatial.dtype)


def visual_embed_fast(self, pixel_values, pixel_mask, max_image_length=200):
    """Drop-in for ViltEmbeddingsCVP.visual_embed: (ParamPair tokens, mask, (patch_index, (H, W))).

    The reference also keeps all valid patches: its ``linspace`` subsampling only acts above the 256-token cap,
    and the ViLT processor's 384x639 canvas holds 228 patches. Both versions mask their padding patches.
    A batch canvas above ``TARGET_PATCHES`` patches (mixed orientations) falls back to the reference.
    """
    x = self.patch_embeddings(pixel_values)                                    # ParamPair [B, C, H, W]
    batch_size, num_channels, height, width = x.mean.shape
    device = x.mean.device
    x_mask = F.interpolate(pixel_mask[:, None, :, :].float(), size=(height, width)).long()
    x_h = x_mask[:, 0].sum(dim=1)[:, 0]                                        # valid rows per image
    x_w = x_mask[:, 0].sum(dim=2)[:, 0]                                        # valid cols per image
    patch_dim = self.config.image_size // self.config.patch_size

    if cvp_config.mean_forward_mode:
        cls_token, cls_token_var = self.cls_token, torch.zeros_like(self.cls_token)
        pos, pos_var = self.position_embeddings, torch.zeros_like(self.position_embeddings)
    else:
        cls_token, cls_token_var = self.cls_token, self.cls_token_var
        pos, pos_var = self.position_embeddings, self.position_embeddings_var

    spatial_mean = pos[:, 1:, :].transpose(1, 2).view(1, num_channels, patch_dim, patch_dim)
    spatial_var = pos_var[:, 1:, :].transpose(1, 2).view(1, num_channels, patch_dim, patch_dim)
    pos_mean = _resize_pos_grid(spatial_mean, x_h, x_w, height, width).flatten(2).transpose(1, 2)
    pos_var_ = _resize_pos_grid(spatial_var, x_h, x_w, height, width).flatten(2).transpose(1, 2)
    x_mean = x.mean.flatten(2).transpose(1, 2)                                 # [B, HW, C]
    x_var = x.var.flatten(2).transpose(1, 2)
    x_mask = x_mask.flatten(1)                                                 # [B, HW]
    hw = height * width
    patch_index = torch.stack(torch.meshgrid(
        torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij"),
        dim=-1).view(1, hw, 2).expand(batch_size, -1, -1)                      # [B, HW, 2]

    # Valid patches first (raster order), then non-valid (raster order): the key is unique per
    # row, so argsort is a deterministic partition. The ViLT processor's canvas (shortest edge
    # 384, longest <= 640) holds at most 12 x 20 = 240 patches per image, so every valid patch is
    # kept and the sequence is zero-padded to TARGET_PATCHES. A BATCH canvas above 256 patches
    # (mixed orientations: 384 x 640 next to 640 x 384 pads to 640 x 640 = 400) goes to the
    # compiler-disabled reference — one graph break per such batch, and the only one left in the
    # calibration forward. Both attempts to keep it in the fast path crashed Inductor under dynamic
    # canvas dims: a symbolic Min(HW, 256) (CantSplit) and a static cut
    # select[:, :256] under a Python branch (CantSplit "49152*s23 + 12632064 not divisible by
    # 64*s23 + 16448"). Revisit only with a GPU repro in hand.
    if hw > TARGET_PATCHES:
        return self.visual_embed_reference(pixel_values, pixel_mask, max_image_length)
    n_keep = hw
    arange = torch.arange(hw, device=device)
    select = ((1 - x_mask) * hw + arange).argsort(dim=1)                       # [B, HW]
    gather3 = lambda t: t.gather(1, select.unsqueeze(-1).expand(-1, -1, t.shape[-1]))
    x_mean, x_var = gather3(x_mean), gather3(x_var)
    pos_mean, pos_var_ = gather3(pos_mean), gather3(pos_var_)
    patch_index = gather3(patch_index)
    x_mask = x_mask.gather(1, select)

    x_mean = torch.cat((cls_token.expand(batch_size, -1, -1), x_mean), dim=1)
    x_var = torch.cat((cls_token_var.expand(batch_size, -1, -1), x_var), dim=1)
    pos_mean = torch.cat((pos[:, 0, :][:, None, :].expand(batch_size, -1, -1), pos_mean), dim=1)
    pos_var_ = torch.cat((pos_var[:, 0, :][:, None, :].expand(batch_size, -1, -1), pos_var_), dim=1)
    out = self.dropout(ParamPair(x_mean + pos_mean, x_var + pos_var_))         # independent components add
    x_mask = torch.cat([torch.ones(batch_size, 1, dtype=x_mask.dtype, device=device), x_mask], dim=1)

    pad_len = TARGET_PATCHES - n_keep                                          # static per canvas shape
    if pad_len > 0:
        out = ParamPair(
            torch.cat([out.mean, out.mean.new_zeros(batch_size, pad_len, num_channels)], dim=1),
            torch.cat([out.var, out.var.new_zeros(batch_size, pad_len, num_channels)], dim=1))
        x_mask = torch.cat([x_mask, x_mask.new_zeros(batch_size, pad_len)], dim=1)
    return out, x_mask, (patch_index, (height, width))
