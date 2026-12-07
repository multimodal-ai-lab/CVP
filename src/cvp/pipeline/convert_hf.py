"""Automatic CVP twins of Hugging Face models by a module walk: torch.fx cannot trace them.

Each core layer is built from its HF module with the posterior variances (`_load`: the HF state plus a `<param>_var`
entry per parameter). One small layer class per HF layer class holds the core layers and the site slots (VarianceScale
modules, `BranchScale` on a ViT residual branch, `DualScale` on a VLM token sequence) and runs the hand twins'
operations in their order; the core layers keep the HF parameter order, so a FlatSampler draws the same weights.
`hf_vit(model, variances)` returns the ConvertedTwin of an HF ViTForImageClassification (placement.vit_sites "10n+4"),
`hf_vlm(model, variances)` that of an HF ViLT VQA, BEiT-3 VQA or BEiT-3 NLVR2 model (placement.dual_sites; input: the
batch dict), a VLMTwin, whose tie_modalities() shares one scale per site between the text and the image tokens. Each
encoder layer runs as two halves (attention, FFN), the VLMs' block boundaries.

    twin = hf_vit(net, variances)   # variances: {MAP parameter name: variance}
"""
import re

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from cvp.models.cvp.activations import ActivationFunctionCVP
from cvp.models.cvp.generic import VarianceScale
from cvp.models.cvp.linear import EmbeddingCVP, LinearLayerCVP
from cvp.models.cvp.norms import LayerNormCVP
from cvp.models.cvp.pair import ParamPair, residual
from cvp.models.twins.beit3 import (
    Beit3LayerNormCVP,
    Beit3MultiheadAttentionCVP,
    Beit3PositionEmbeddingsCVP,
    Beit3VisionEmbeddingCVP,
)
from cvp.models.twins.vilt import ViltAttentionCVP, ViltEmbeddingsCVP
from cvp.models.twins.vit import ViTAttentionCVP, ViTEmbeddingsCVP
from cvp.pipeline import placement as P
from cvp.pipeline.convert import ConvertedTwin


class BranchScale(VarianceScale):
    """A residual branch's scale: the variance times T = exp(log_T), not T^2 (the ViT-B twins' branch slots)."""

    def forward(self, x: ParamPair) -> ParamPair:
        if self.mode != "scale":
            raise NotImplementedError(f"a branch slot takes the scale act only, not {self.mode!r}")
        return ParamPair(x.mean, x.var * self.log_T.exp())


def _load(cvp: nn.Module, hf: nn.Module, path: str, vd: dict) -> nn.Module:
    """cvp with hf's state and, for every parameter p of hf, p_var = vd[path.p]; every key must match."""
    prefix = f"{path}." if path else ""
    state = hf.state_dict() | {f"{k}_var": vd[f"{prefix}{k}"] for k, _ in hf.named_parameters()}
    cvp.load_state_dict(state, strict=True)
    return cvp


class ViTLayerSites(nn.Module):
    """An HF ViTLayer with its sites: pre_ln1, ln1_out, attn_br, post_attn, pre_ln2, ln2_out, pre_act, act_out, ffn_br
    and post_ffn (the ViT-B twins' per-layer order of operations)."""

    def __init__(self, layer: nn.Module, config, path: str, vd: dict, slots: dict):
        super().__init__()
        self.layernorm_before = _load(LayerNormCVP.from_layernorm(layer.layernorm_before), layer.layernorm_before,
            f"{path}.layernorm_before", vd)
        self.attention = _load(ViTAttentionCVP(config), layer.attention, f"{path}.attention", vd)
        self.layernorm_after = _load(LayerNormCVP.from_layernorm(layer.layernorm_after), layer.layernorm_after,
            f"{path}.layernorm_after", vd)
        self.fc1 = _load(LinearLayerCVP.from_linear(layer.mlp.fc1), layer.mlp.fc1, f"{path}.mlp.fc1", vd)
        self.act = ActivationFunctionCVP(layer.mlp.activation_fn)
        self.fc2 = _load(LinearLayerCVP.from_linear(layer.mlp.fc2), layer.mlp.fc2, f"{path}.mlp.fc2", vd)
        self.slots = nn.ModuleDict(slots)

    def forward(self, x: ParamPair) -> ParamPair:
        s = self.slots
        a = s["attn_br"](self.attention(s["ln1_out"](self.layernorm_before(s["pre_ln1"](x)))))
        x = s["post_attn"](residual(x, a))
        h = self.fc1(s["ln2_out"](self.layernorm_after(s["pre_ln2"](x))))
        h = s["ffn_br"](self.fc2(s["act_out"](self.act(s["pre_act"](h)))))
        return s["post_ffn"](residual(x, h))


class ViTSites(nn.Module):
    """An HF ViTForImageClassification with its sites: embed_out, the layers', pre_final_ln, final_ln_out and
    pre_logit. features: the head input (the CLS token after final_ln_out); head: its logit pair (HEAD_SLOTS)."""
    FEATURES, HEAD_SLOTS = "final_ln_out", ("pre_logit",)

    def __init__(self, model: nn.Module, vd: dict, slots: dict):
        super().__init__()
        vit, config = model.vit, model.config
        self.embeddings = _load(ViTEmbeddingsCVP(config), vit.embeddings, "vit.embeddings", vd)
        self.layers = nn.ModuleList([ViTLayerSites(layer, config, f"vit.layers.{i}", vd,
            {g: slots[f"{g}.{i}"] for g in LAYER_SLOTS}) for i, layer in enumerate(vit.layers)])
        self.layernorm = _load(LayerNormCVP.from_layernorm(vit.layernorm), vit.layernorm, "vit.layernorm", vd)
        self.classifier = _load(LinearLayerCVP.from_linear(model.classifier), model.classifier, "classifier", vd)
        self.slots = nn.ModuleDict({k: v for k, v in slots.items() if "." not in k})

    def features(self, pixel_values: torch.Tensor) -> ParamPair:
        s = self.slots
        x = s["embed_out"](self.embeddings(pixel_values))
        for layer in self.layers:   # under autograd each layer recomputes its activations in backward (fit memory)
            x = ParamPair(*checkpoint(_layer_pair, layer, x.mean, x.var, use_reentrant=False)) \
                if torch.is_grad_enabled() else layer(x)
        return _cls(s["final_ln_out"](self.layernorm(s["pre_final_ln"](x))), 0)

    def head(self, h: ParamPair) -> ParamPair:
        return self.slots["pre_logit"](self.classifier(h))

    def forward(self, pixel_values: torch.Tensor) -> ParamPair:
        return self.head(self.features(pixel_values))


def _layer_pair(layer: ViTLayerSites, mean: torch.Tensor, var: torch.Tensor) -> tuple:
    y = layer(ParamPair(mean, var))
    return y.mean, y.var


LAYER_SLOTS = ("pre_ln1", "ln1_out", "attn_br", "post_attn", "pre_ln2", "ln2_out", "pre_act", "act_out", "ffn_br",
    "post_ffn")


def hf_vit(model: nn.Module, variances: dict) -> ConvertedTwin:
    """The ConvertedTwin of an HF ViTForImageClassification (eval mode) under the global rules, every scale at T = 1,
    each sized to its value's width. Raises if a parameter has no variance or a variance names no parameter."""
    if set(variances) != {k for k, _ in model.named_parameters()}:
        raise ValueError(f"variances for {len(variances)} of {sum(1 for _ in model.parameters())} parameters")
    cfg = model.config
    sites = P.vit_sites(cfg.num_hidden_layers, "10n+4")
    width = {"pre_act": cfg.intermediate_size, "act_out": cfg.intermediate_size, "pre_logit": cfg.num_labels}
    scales = [(BranchScale if s.kind == "branch" else VarianceScale)(width.get(s.name.split(".")[0], cfg.hidden_size))
        for s in sites]
    net = ViTSites(model, variances, {s.name: m for s, m in zip(sites, scales)})
    twin = ConvertedTwin(net, sites, scales)
    return twin.to(next(model.parameters()).device).eval()


# ── the vision-language models: one scale per modality on the token sequence ──────────────────────────────────────

class DualScale(nn.Module):
    """A site on the VLM token sequence: the language scale on the text tokens, the vision scale on the image tokens
    (m = 1, shape [B, L, 1]), var * ((1 - m) T_lang^2 + m T_vis^2)."""

    def __init__(self, lang: VarianceScale, vis: VarianceScale):
        super().__init__()
        self.lang, self.vis = lang, vis

    def forward(self, x: ParamPair, m: torch.Tensor) -> ParamPair:
        if self.lang.mode != "scale" or self.vis.mode != "scale":
            raise NotImplementedError("a dual slot takes the scale act only")
        return ParamPair(x.mean, x.var * ((1 - m) * self.lang.log_T.exp() ** 2 + m * self.vis.log_T.exp() ** 2))


def _half(fn, *args) -> ParamPair:
    """fn(*args), a layer half; under autograd it recomputes its activations in backward (fit memory)."""
    if not torch.is_grad_enabled():
        return fn(*args)
    return ParamPair(*checkpoint(lambda *a: tuple(fn(*a)), *args, use_reentrant=False))


def _slots(sc: dict, i: int, dual: tuple, expert: tuple = ()) -> dict:
    """Layer i's slots: a DualScale per dual group, the language and vision scale of each expert group."""
    out = {g: DualScale(sc[f"{g}_lang.{i}"], sc[f"{g}_vis.{i}"]) for g in dual}
    return out | {f"{g}_{mod}": sc[f"{g}_{mod}.{i}"] for g in expert for mod in ("lang", "vis")}


def _top(sc: dict, embed: str) -> nn.ModuleDict:
    """The model-level slots: every site without a layer index, and the embedding's DualScale as `embed`."""
    return nn.ModuleDict({k: v for k, v in sc.items() if "." not in k}
        | {"embed": DualScale(sc[f"{embed}_lang"], sc[f"{embed}_vis"])})


def _cls(x: ParamPair, i: int) -> ParamPair:
    return ParamPair(x.mean[:, i, :], x.var[:, i, :])


VILT_DUAL = ("pre_ln1", "post_attn", "pre_ln2", "pre_act", "post_ffn", "branch_attn", "branch_ffn", "post_act",
    "ln1_out", "ln2_out")


class ViltLayerSites(nn.Module):
    """An HF ViltLayer with its dual sites (VILT_DUAL)."""

    def __init__(self, layer: nn.Module, config, path: str, vd: dict, slots: dict):
        super().__init__()
        self.attention = _load(ViltAttentionCVP(config), layer.attention, f"{path}.attention", vd)
        self.fc1 = _load(LinearLayerCVP.from_linear(layer.intermediate.dense), layer.intermediate.dense,
            f"{path}.intermediate.dense", vd)
        self.act = ActivationFunctionCVP(layer.intermediate.intermediate_act_fn)
        self.fc2 = _load(LinearLayerCVP.from_linear(layer.output.dense), layer.output.dense, f"{path}.output.dense", vd)
        self.layernorm_before = _load(LayerNormCVP.from_layernorm(layer.layernorm_before), layer.layernorm_before,
            f"{path}.layernorm_before", vd)
        self.layernorm_after = _load(LayerNormCVP.from_layernorm(layer.layernorm_after), layer.layernorm_after,
            f"{path}.layernorm_after", vd)
        self.slots = nn.ModuleDict(slots)

    def attn_half(self, x: ParamPair, m: torch.Tensor, ext: torch.Tensor) -> ParamPair:
        s = self.slots
        h = s["ln1_out"](self.layernorm_before(s["pre_ln1"](x, m)), m)
        a = s["branch_attn"](self.attention(h, ext, None, output_attentions=False)[0], m)
        return s["post_attn"](residual(x, a), m)

    def ffn_half(self, x: ParamPair, m: torch.Tensor) -> ParamPair:
        s = self.slots
        h = self.fc1(s["ln2_out"](self.layernorm_after(s["pre_ln2"](x, m)), m))
        h = s["branch_ffn"](self.fc2(s["post_act"](self.act(s["pre_act"](h, m)), m)), m)
        return s["post_ffn"](residual(x, h), m)

    def forward(self, x: ParamPair, m: torch.Tensor, ext: torch.Tensor) -> ParamPair:
        return _half(self.ffn_half, _half(self.attn_half, x, m, ext), m)


class ViltSites(nn.Module):
    """An HF ViltForQuestionAnswering with its sites (dual_sites "viltvqa"): the text tokens first, then the image's.
    features: the head input (the pooler output, post_pool); head: the classifier MLP's logit pair (HEAD_SLOTS)."""
    FEATURES, HEAD_SLOTS = "post_pool", ("head_in", "pre_head_act", "head_act_out", "pre_logit")

    def __init__(self, model: nn.Module, vd: dict, sc: dict):
        super().__init__()
        vilt, config = model.vilt, model.config
        self.embeddings = _load(ViltEmbeddingsCVP(config), vilt.embeddings, "vilt.embeddings", vd)
        self.layers = nn.ModuleList([ViltLayerSites(layer, config, f"vilt.encoder.layer.{i}", vd,
            _slots(sc, i, VILT_DUAL)) for i, layer in enumerate(vilt.encoder.layer)])
        self.layernorm = _load(LayerNormCVP.from_layernorm(vilt.layernorm), vilt.layernorm, "vilt.layernorm", vd)
        self.pooler = _load(LinearLayerCVP.from_linear(vilt.pooler.dense), vilt.pooler.dense, "vilt.pooler.dense", vd)
        self.pooler_act = ActivationFunctionCVP(vilt.pooler.activation)
        c = model.classifier
        self.classifier = nn.ModuleList([_load(LinearLayerCVP.from_linear(c[0]), c[0], "classifier.0", vd),
            _load(LayerNormCVP.from_layernorm(c[1]), c[1], "classifier.1", vd), ActivationFunctionCVP(c[2]),
            _load(LinearLayerCVP.from_linear(c[3]), c[3], "classifier.3", vd)])
        self.slots = _top(sc, "embed_out")

    def features(self, batch: dict) -> ParamPair:
        s = self.slots
        x, masks = self.embeddings(batch["input_ids"], batch["attention_mask"], batch["token_type_ids"],
            batch["pixel_values"], batch["pixel_mask"], None, None)
        m = torch.zeros(x.mean.shape[:2] + (1,), dtype=x.var.dtype, device=x.mean.device)
        m[:, batch["input_ids"].shape[1]:] = 1
        dt = x.mean.dtype
        ext = (1.0 - masks[:, None, None, :].to(dt)) * torch.finfo(dt).min
        x = s["embed"](x, m)
        for layer in self.layers:
            x = layer(x, m, ext)
        x = s["final_ln_out"](self.layernorm(s["pre_final_ln"](x)))
        return s["post_pool"](self.pooler_act(s["pre_pool_act"](self.pooler(_cls(x, 0)))))

    def head(self, h: ParamPair) -> ParamPair:
        s, c = self.slots, self.classifier
        h = c[1](s["head_in"](c[0](h)))
        h = s["head_act_out"](c[2](s["pre_head_act"](h)))
        return s["pre_logit"](c[3](h))

    def forward(self, batch: dict) -> ParamPair:
        return self.head(self.features(batch))


BEIT3_DUAL = ("pre_ln1", "post_attn", "pre_ln2", "post_ffn", "ln1_out", "attn_br", "ln2_out", "ffn_br")
BEIT3_EXPERT = ("pre_act", "act_out", "fln_out")   # one scale per FFN expert: lang the text expert, vis the image's


def _expert(ffn: nn.Module, path: str, vd: dict) -> nn.ModuleDict:
    """A Beit3FeedForwardNetwork's core layers, in its parameter order."""
    out = {"fc1": _load(LinearLayerCVP.from_linear(ffn.fc1), ffn.fc1, f"{path}.fc1", vd),
        "fc2": _load(LinearLayerCVP.from_linear(ffn.fc2), ffn.fc2, f"{path}.fc2", vd)}
    if ffn.ffn_layernorm is not None:
        out["ffn_layernorm"] = _load(LayerNormCVP.from_layernorm(ffn.ffn_layernorm), ffn.ffn_layernorm,
            f"{path}.ffn_layernorm", vd)
    return nn.ModuleDict(out | {"act": ActivationFunctionCVP(ffn.activation_fn)})


class Beit3LayerSites(nn.Module):
    """An HF Beit3EncoderLayer with its dual sites (BEIT3_DUAL) and the per-expert sites of its multiway FFN
    (BEIT3_EXPERT); the image tokens come first (split position sp)."""

    def __init__(self, layer: nn.Module, config, path: str, vd: dict, slots: dict):
        super().__init__()
        self.self_attn = _load(Beit3MultiheadAttentionCVP(config), layer.self_attn, f"{path}.self_attn", vd)
        self.self_attn_layer_norm = _load(Beit3LayerNormCVP(config), layer.self_attn_layer_norm,
            f"{path}.self_attn_layer_norm", vd)
        self.ffn = nn.ModuleDict({e: _expert(getattr(layer.ffn, e), f"{path}.ffn.{e}", vd) for e in ("text", "image")})
        self.final_layer_norm = _load(Beit3LayerNormCVP(config), layer.final_layer_norm, f"{path}.final_layer_norm",
            vd)
        self.normalize_before = layer.normalize_before
        self.slots = nn.ModuleDict(slots)

    def attn_half(self, x: ParamPair, m: torch.Tensor, mask: torch.Tensor, sp: int) -> ParamPair:
        s = self.slots
        h = s["ln1_out"](self.self_attn_layer_norm(s["pre_ln1"](x, m), split_position=sp), m)
        a = self.self_attn(query=h, key=h, value=h, attention_mask=mask, multiway_split_position=sp,
            output_attentions=False)[0]
        return s["post_attn"](residual(x, s["attn_br"](a, m)), m)

    def _run_expert(self, e: str, h: ParamPair, mod: str) -> ParamPair:
        f, s = self.ffn[e], self.slots
        shape = h.shape
        h = f["fc1"](h.reshape(-1, h.size(-1)))
        h = s[f"act_out_{mod}"](f["act"](s[f"pre_act_{mod}"](h)))
        if "ffn_layernorm" in f:
            h = s[f"fln_out_{mod}"](f["ffn_layernorm"](h))
        return f["fc2"](h).view(shape)

    def ffn_half(self, x: ParamPair, m: torch.Tensor, sp: int) -> ParamPair:
        s = self.slots
        h = s["ln2_out"](self.final_layer_norm(s["pre_ln2"](x, m), split_position=sp), m)
        if sp == -1:
            h = self._run_expert("image", h, "vis")
        elif sp == 0:
            h = self._run_expert("text", h, "lang")
        else:
            img, txt = torch.split(h, [sp, h.size(1) - sp], dim=1)
            h = ParamPair.cat([self._run_expert("image", img, "vis"), self._run_expert("text", txt, "lang")], dim=1)
        out = residual(x, s["ffn_br"](h, m))
        if not self.normalize_before:
            out = self.final_layer_norm(out, split_position=sp)
        return s["post_ffn"](out, m)

    def forward(self, x: ParamPair, m: torch.Tensor, mask: torch.Tensor, sp: int) -> ParamPair:
        return _half(self.ffn_half, _half(self.attn_half, x, m, mask, sp), m, sp)


class Beit3Sites(nn.Module):
    """An HF Beit3ForQuestionAnswering (dual_sites "beitvqa") or Beit3ForImagesAndTextClassification (NLVR2: the two
    images of an item through the encoder as two rows; "beitnlvr2", its pool_slot unused) with its sites. features:
    the head input (post_pool: the pooler output, NLVR2 the two images' CLS tokens concatenated); head: the
    classifier's logit pair (HEAD_SLOTS)."""
    FEATURES = "post_pool"

    def __init__(self, model: nn.Module, vd: dict, sc: dict):
        super().__init__()
        beit3, config, enc = model.beit3, model.config, model.beit3.encoder
        self.nlvr2 = beit3.pooler is None
        self.text_embedding = _load(EmbeddingCVP.from_embedding(beit3.text_embedding), beit3.text_embedding,
            "beit3.text_embedding", vd)
        self.vision_embedding = _load(Beit3VisionEmbeddingCVP(config), beit3.vision_embedding,
            "beit3.vision_embedding", vd)
        self.embed_positions = _load(Beit3PositionEmbeddingsCVP(config), enc.embed_positions,
            "beit3.encoder.embed_positions", vd)
        self.layers = nn.ModuleList([Beit3LayerSites(layer, config, f"beit3.encoder.layers.{i}", vd,
            _slots(sc, i, BEIT3_DUAL, BEIT3_EXPERT)) for i, layer in enumerate(enc.layers)])
        self.fc_norm = None if enc.fc_norm is None else _load(Beit3LayerNormCVP(config), enc.fc_norm,
            "beit3.encoder.fc_norm", vd)
        if self.nlvr2:
            c = model.classifier
            self.classifier = nn.ModuleList([_load(LayerNormCVP.from_layernorm(c.norm1), c.norm1, "classifier.norm1",
                vd), _load(LinearLayerCVP.from_linear(c.dense1), c.dense1, "classifier.dense1", vd),
                _load(LayerNormCVP.from_layernorm(c.norm2), c.norm2, "classifier.norm2", vd),
                ActivationFunctionCVP(c.act), _load(LinearLayerCVP.from_linear(c.dense2), c.dense2, "classifier.dense2",
                vd)])
        else:
            p, c = beit3.pooler, model.classifier
            self.pooler = nn.ModuleList([_load(LayerNormCVP.from_layernorm(p.norm), p.norm, "beit3.pooler.norm", vd),
                _load(LinearLayerCVP.from_linear(p.dense), p.dense, "beit3.pooler.dense", vd),
                ActivationFunctionCVP(p.activation)])
            self.classifier = nn.ModuleList([_load(LinearLayerCVP.from_linear(c[0]), c[0], "classifier.0", vd),
                _load(LayerNormCVP.from_layernorm(c[1]), c[1], "classifier.1", vd), ActivationFunctionCVP(c[2]),
                _load(LinearLayerCVP.from_linear(c[3]), c[3], "classifier.3", vd)])
        self.slots = _top(sc, "embed")
        self.HEAD_SLOTS = ("head_norm1_out", "head_dense1_out", "pre_head_act", "head_act_out", "pre_logit") \
            if self.nlvr2 else ("head_fc0_out", "pre_head_act", "head_act_out", "pre_logit")

    def encode(self, input_ids: torch.Tensor, pixel_values: torch.Tensor, text_mask: torch.Tensor) -> tuple:
        """(the encoder output with pre_final_ln applied, the split position sp)."""
        s = self.slots
        vis = self.vision_embedding(pixel_values, None)
        sp = vis.size(1)
        x = torch.cat([vis, self.text_embedding(input_ids)], dim=1)
        m = torch.zeros(x.mean.shape[:2] + (1,), dtype=x.var.dtype, device=x.mean.device)
        m[:, :sp] = 1
        ones = torch.ones(vis.shape[:-1], device=vis.mean.device, dtype=torch.bool)
        mask = torch.cat([ones, text_mask.bool()], dim=1)
        x = x + self.embed_positions(x, text_end_position=None, multiway_split_position=sp)
        x = s["embed"](x * mask.unsqueeze(-1).type_as(x), m)
        for layer in self.layers:
            x = layer(x, m, mask, sp)
        if self.fc_norm is not None:
            x = self.fc_norm(x, split_position=sp)
        return s["pre_final_ln"](x), sp

    def features(self, batch: dict) -> ParamPair:
        s = self.slots
        if not self.nlvr2:
            x, _ = self.encode(batch["input_ids"], batch["pixel_values"], batch["attention_mask"])
            norm, dense, act = self.pooler
            return s["post_pool"](act(s["pre_pool_act"](dense(s["pool_ln_out"](norm(_cls(x, 0)))))))
        ids, am = batch["input_ids"], batch["attention_mask"]
        n = ids.size(0)
        img1, img2 = batch["pixel_values"].split(1, dim=1)
        x, sp = self.encode(torch.cat([ids, ids], dim=0), torch.cat([img1.squeeze(1), img2.squeeze(1)], dim=0),
            torch.cat([am, am], dim=0))
        h = ParamPair.cat([_cls(x, 0), _cls(x, sp)], dim=-1)
        return s["post_pool"](ParamPair.cat([h[:n], h[n:]], dim=-1))

    def head(self, h: ParamPair) -> ParamPair:
        s, c = self.slots, self.classifier
        if not self.nlvr2:
            h = c[1](s["head_fc0_out"](c[0](h)))
            h = s["head_act_out"](c[2](s["pre_head_act"](h)))
            return s["pre_logit"](c[3](h))
        h = s["head_dense1_out"](c[1](s["head_norm1_out"](c[0](h))))
        h = s["head_act_out"](c[3](s["pre_head_act"](c[2](h))))
        return s["pre_logit"](c[4](h))

    def forward(self, batch: dict) -> ParamPair:
        return self.head(self.features(batch))


class VLMTwin(ConvertedTwin):
    """A VLM's ConvertedTwin over placement.dual_sites; tie_modalities() gives a lang site and its vis site one scale."""

    def n_temperatures(self) -> int:
        """The trainable scale values; a scale that two sites share counts once."""
        return sum(p.numel() for p in {id(m.log_T): m.log_T for m in self._scales if m.log_T.requires_grad}.values())

    def tie_modalities(self) -> "VLMTwin":
        """Self, each vis site's scale parameter replaced by its lang site's (the name with _lang for _vis), after
        place_scales. The fit state keeps one entry per site, each vis entry equal to its lang entry, so a dual twin
        loads it unchanged. Raises when the two sites of a pair differ in whether they train."""
        index = {s.name: i for i, s in enumerate(self._sites)}
        for i, s in enumerate(self._sites):
            if "vis" not in s.tags:
                continue
            j = index[re.sub(r"_vis(?=\.|$)", "_lang", s.name)]
            vis, lang = self._scales[i], self._scales[j]
            if vis.log_T.requires_grad != lang.log_T.requires_grad or self._mask[i] != self._mask[j]:
                raise ValueError(f"{s.name} / {self._sites[j].name}: one trains, the other does not")
            vis.log_T = lang.log_T
        return self


def hf_vlm(model: nn.Module, variances: dict) -> VLMTwin:
    """The ConvertedTwin of an HF ViltForQuestionAnswering, Beit3ForQuestionAnswering or
    Beit3ForImagesAndTextClassification (eval mode) under the global maps, every scale a scalar at T = 1. Raises if a
    parameter has no variance or a variance names no parameter."""
    if set(variances) != {k for k, _ in model.named_parameters()}:
        raise ValueError(f"variances for {len(variances)} of {sum(1 for _ in model.parameters())} parameters")
    vilt = hasattr(model, "vilt")
    spec = "viltvqa" if vilt else "beitvqa" if model.beit3.pooler is not None else "beitnlvr2"
    sites = P.dual_sites(model.config.num_hidden_layers, spec)
    scales = [VarianceScale() for _ in sites]
    sc = {s.name: m for s, m in zip(sites, scales)}
    net = ViltSites(model, variances, sc) if vilt else Beit3Sites(model, variances, sc)
    twin = VLMTwin(net, sites, scales)
    return twin.to(next(model.parameters()).device).eval()
