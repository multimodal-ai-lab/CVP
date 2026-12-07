"""The plain MAP networks that CVP defines itself; the converter (cvp.pipeline.convert) builds their twins.

- `VisionTransformer`: the sub-tiny ViT of the CIFAR ViTs (fused qkv); ivon-experiments' posteriors/train_map.py trains
    it.
- `resnet50_frn`: the IVON paper's ImageNet ResNet-50 with FilterResponseNorm (FRN + TLU).

    net = VisionTransformer(nc=100, d=192, depth=12, h=3, r=4)
"""
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn


class PatchEmbed(nn.Module):
    def __init__(self, img=32, p=4, c=3, d=192):
        super().__init__()
        self.num_patches = (img // p) ** 2
        self.proj = nn.Conv2d(c, d, kernel_size=p, stride=p)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class Attention(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.dh, self.scale = h, d // h, (d // h) ** -0.5
        self.qkv = nn.Linear(d, d * 3)
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        B, N, _C = x.shape
        q, k, v = (
            self.qkv(x)
            .reshape(B, N, 3, self.h, self.dh)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        attn = (q @ k.transpose(-2, -1)) * self.scale
        ctx = attn.softmax(dim=-1) @ v
        return self.proj(ctx.transpose(1, 2).reshape(B, N, -1))


class FFN(nn.Module):
    def __init__(self, d, r):
        super().__init__()
        self.fc1 = nn.Linear(d, d * r)
        self.fc2 = nn.Linear(d * r, d)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, d, h, r):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.attn = Attention(d, h)
        self.n2 = nn.LayerNorm(d)
        self.ffn = FFN(d, r)

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.ffn(self.n2(x))


class VisionTransformer(nn.Module):
    """The sub-tiny ViT: patch embedding, CLS token, pre-norm blocks with fused-qkv attention, logits of the CLS
    token."""

    def __init__(self, img=32, p=4, c=3, nc=10, d=192, depth=6, h=3, r=2):
        super().__init__()
        self.patch_embed = PatchEmbed(img, p, c, d)
        N = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d))
        self.pos_embed = nn.Parameter(torch.zeros(1, N + 1, d))
        self.blocks = nn.ModuleList([Block(d, h, r) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, nc)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def embed(self, x):
        B = x.shape[0]
        x = torch.cat([self.cls_token.expand(B, -1, -1), self.patch_embed(x)], 1)
        x = x + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)[:, 0]

    def forward(self, x):
        return self.head(self.embed(x))


class FilterResponseNorm(nn.Module):
    def __init__(self, num_filters: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        shape = (1, num_filters, 1, 1)
        self.tau   = nn.Parameter(torch.zeros(shape))
        self.beta  = nn.Parameter(torch.zeros(shape))
        self.gamma = nn.Parameter(torch.ones(shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        nu2 = x.square().mean(dim=[2, 3], keepdim=True)
        x = x / (nu2 + self.eps).sqrt()
        return torch.max(self.gamma * x + self.beta, self.tau)


def _conv3x3(in_ch, out_ch, stride=1, groups=1, dilation=1):
    return nn.Conv2d(
        in_ch, out_ch, 3, stride=stride, padding=dilation,
        groups=groups, bias=False, dilation=dilation,
    )


def _conv1x1(in_ch, out_ch, stride=1):
    return nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)


# Module-level singleton: a partial() in an argument default is built once at import
# either way, and ruff (B008) wants that said explicitly.
_DEFAULT_ACTIVATION = partial(nn.ReLU, inplace=True)


class _Bottleneck(nn.Module):
    expansion = 4

    def __init__(
        self, inplanes, planes, stride=1, downsample=None,
        groups=1, base_width=64, dilation=1,
        activation=_DEFAULT_ACTIVATION, norm_layer=None,
    ):
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.0)) * groups
        self.conv1      = _conv1x1(inplanes, width)
        self.bn1        = norm_layer(width)
        self.conv2      = _conv3x3(width, width, stride, groups, dilation)
        self.bn2        = norm_layer(width)
        self.conv3      = _conv1x1(width, planes * self.expansion)
        self.bn3        = norm_layer(planes * self.expansion)
        self.relu       = activation()
        self.downsample = downsample
        self.stride     = stride

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class _ResNet(nn.Module):
    def __init__(
        self, block, layers, num_classes=1000,
        groups=1, width_per_group=64,
        activation=_DEFAULT_ACTIVATION, norm_layer=None,
    ):
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer
        self._activation = activation
        self.inplanes    = 64
        self.dilation    = 1
        self.groups      = groups
        self.base_width  = width_per_group
        self.conv1   = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1     = norm_layer(64)
        self.relu    = activation()
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1  = self._make_layer(block, 64,  layers[0])
        self.layer2  = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3  = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4  = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc      = nn.Linear(512 * block.expansion, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def _make_layer(self, block, planes, num_blocks, stride=1):
        norm_layer = self._norm_layer
        activation = self._activation
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                _conv1x1(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )
        layers = [block(self.inplanes, planes, stride, downsample,
                        self.groups, self.base_width, self.dilation,
                        activation, norm_layer)]
        self.inplanes = planes * block.expansion
        for _ in range(1, num_blocks):
            layers.append(block(self.inplanes, planes,
                                groups=self.groups, base_width=self.base_width,
                                dilation=self.dilation,
                                activation=activation, norm_layer=norm_layer))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x); x = self.layer2(x)
        x = self.layer3(x); x = self.layer4(x)
        return self.fc(torch.flatten(self.avgpool(x), 1))


def resnet50_frn(num_classes: int = 1000) -> nn.Module:
    """The IVON paper's ImageNet ResNet-50: FilterResponseNorm (FRN + TLU) in every norm slot, Identity activations."""
    return _ResNet(
        _Bottleneck, [3, 4, 6, 3], num_classes=num_classes,
        activation=nn.Identity, norm_layer=FilterResponseNorm,
    )
