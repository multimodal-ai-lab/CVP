"""ViTLogits: the HF ViT whose forward returns the logit tensor (the pipeline calls net(x) and expects logits).

A module of its own, so that importing the checkpoint readers (cvp.models.loaders) does not load transformers.

    net = ViTLogits(ViTConfig.from_pretrained("google/vit-base-patch16-224-in21k", num_labels=10))
"""
import torch
from transformers import ViTForImageClassification


class ViTLogits(ViTForImageClassification):
    """The HF ViT returning the logit tensor."""

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return super().forward(pixel_values=pixel_values).logits
