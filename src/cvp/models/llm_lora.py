"""The networks of the Llama-2-7B LoRA posteriors (IVON-LoRA, BLoB) for cvp.pipeline.adapters.llm.

A Network loads one posterior of one task and seed: the int8 base dequantised to fp32, the PEFT adapter at the
posterior mean, the answer-token ids, the task's prompts (cvp.data.text) and the CVP twin (LlamaCVP). It runs only
in the posterior's own venv (Python 3.10 / torch 2.2 at the oldest), whose PYTHONPATH holds CVP's src and the producer
repo (adapters/llm.venv_env), so ivon-lora's model.py and bayesian-peft's packages import by name.

    net = NETWORKS["ivon_lora"]("openbookqa", 21, torch.device("cuda"))
"""
import math
import os
from contextlib import contextmanager

import torch
from torch import nn

from cvp.data.text import BASE_MODEL, BlobPrompts, IvonLoraPrompts
from cvp.models.cvp.linear import LoRALinearCVP
from cvp.models.cvp.pair import ParamPair
from cvp.models.twins.llama import LlamaCVP, linear_cvp, scale_var
from cvp.pipeline.config import BAYESIAN_PEFT, IVON_LORA

IVON_CKPT    = "out/ivon_{task}/{seed}/10000"              # IvonNetwork: the checkpoint under IVON_LORA (step 10000)
BLOB_CKPT    = "checkpoints/blob/meta-llama/Llama-2-7b-hf/{task}/blob-{task}-seed{seed}"   # under BAYESIAN_PEFT
BAYES_EPS    = 0.05                                        # BLoB --bayes-eps: > 0 -> Omega = G^2, < 0 -> softplus(G)
TARGETS      = ["q_proj", "v_proj", "lm_head"]             # BLoB --apply-classhead-lora
LORA_R       = 8                                           # BLoB --lora-r
LORA_ALPHA   = 16                                          # BLoB --lora-alpha
OUTER        = "base_model.model."                         # BLoB's wrapper (a PeftModel) around the PeftModel


def dequantised_base(**load):
    """Llama-2-7B loaded in int8 (`load`: each posterior's from_pretrained keywords), then bitsandbytes' own
    dequantisation (CB * SCB / 127) cast to fp32, so MC and the twin see the same weights."""
    from transformers import AutoModelForCausalLM
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, **load).dequantize()
    base.is_quantized = False               # dequantize() leaves the flag that blocks .float()
    return base.float()


def assert_on_device(objs: dict, device) -> None:
    """Raise unless every tensor a twin reads (parameters, buffers and plain tensor attributes: LlamaCVP keeps
    head_weight / inv_freq / LoRA moments as attributes) sits on `device`."""
    device = torch.device(device)
    bad = []
    for name, obj in objs.items():
        mods = obj.named_modules() if isinstance(obj, nn.Module) else [("", obj)]
        for mname, m in mods:
            tensors = [(k, v) for k, v in vars(m).items() if torch.is_tensor(v)] if isinstance(m, nn.Module) else [
                ("", m)]
            if isinstance(m, nn.Module):
                tensors += list(m.named_parameters(recurse=False)) + list(m.named_buffers(recurse=False))
            bad += [f"{name}.{mname}.{k} ({v.device})" for k, v in tensors
                if v.device.type != device.type or (device.index is not None and v.device.index != device.index)]
    if bad:
        raise RuntimeError(f"{len(bad)} twin tensors not on {device}: {bad[:6]}")


class Network:
    """One posterior's network on `device`: model (the fp32 PEFT model, adapter at the posterior mean), ids (the
    answer tokens), prompts (the task's cvp.data.text prompt set), map_logits(b) -> answer logits [B, K] of the MAP
    network (float32), twin(attn_mode, swiglu, rmsnorm) -> f(input_ids, attention_mask, **temps) -> ParamPair of the
    answer logits (LlamaCVP's temps; a plain function, so a module that holds it registers none of the network's
    weights; hidden=True: f returns (the head input pair at t_fn, the logit pair)), map_hidden(b) -> (the MAP head input,
    logits), head_spec() -> the answer rows of the head as arrays (methods/hybrid_cache.py). `base` (a callable)
    replaces the 8-bit base load."""

    def map_hidden(self, b) -> tuple[torch.Tensor, torch.Tensor]:
        """(the last position's final-RMSNorm output [B, D], the answer logits [B, K]) of map_logits(b), the norm's
        output read by a forward hook."""
        out = {}
        hook = self.model.base_model.model.model.norm.register_forward_hook(
            lambda m, i, o: out.__setitem__("h", o[:, -1].float()))
        try:
            z = self.map_logits(b)
        finally:
            hook.remove()
        return out["h"], z


class IvonNetwork(Network):
    """The 8-bit base dequantised, the saved PEFT adapter, the IVON state (sigma^2 = 1 / (ess (hess + wd)) per LoRA
    entry), ivon-lora's prompts (IvonLoraPrompts) and answer readout (model.WrappedModel)."""

    def __init__(self, task, seed, device, base=None):
        from ivon import IVON
        from model import WrappedModel
        from peft import PeftModel
        ckpt = os.path.join(IVON_LORA, IVON_CKPT.format(task=task, seed=seed))
        base = dequantised_base(load_in_8bit=True) if base is None else base()
        self.model = PeftModel.from_pretrained(base, ckpt, is_trainable=True).eval()
        self.prompts = IvonLoraPrompts(task)
        self.wrapped = WrappedModel(self.model, task, self.prompts.tokenizer).eval()
        self.ids, self.device = self.wrapped.id_list, device
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = IVON(params, lr=0.0, ess=1.0, hess_init=1.0)   # every group value is replaced by load_state_dict
        self.opt.load_state_dict(torch.load(os.path.join(ckpt, "ivon_state.pt"), map_location=device))
        groups = self.opt.param_groups
        if len(groups) != 1 or groups[0]["hess"].numel() != sum(p.numel() for p in params):
            raise RuntimeError("IVON state does not match the adapter's trainable parameters")
        names, self.var = {id(p): n for n, p in self.model.named_parameters()}, {}
        for pg in groups:
            var = 1.0 / (pg["ess"] * (pg["hess"].double() + pg["weight_decay"]))
            off = 0
            for p in pg["params"]:
                self.var[names[id(p)]] = var[off:off + p.numel()].view(p.shape).to(p.dtype)
                off += p.numel()

    def map_logits(self, b):
        return self.wrapped(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).float()

    def head_spec(self) -> dict:
        return {"head_w": self.model.base_model.model.lm_head.weight.detach()[self.ids].float().cpu().numpy()}

    def twin(self, attn_mode, swiglu, rmsnorm, hidden=False):
        """LlamaCVP on the PEFT model's weights, the LoRA means cloned (IVON rebinds p.data); hidden: its head the
        identity, the answer rows applied after (the same logit pair)."""
        llama = self.model.base_model.model.model
        lora = []
        for i, layer in enumerate(llama.layers):
            d = {}
            for k in ("q", "v"):
                mod = getattr(layer.self_attn, f"{k}_proj")
                pre = f"base_model.model.model.layers.{i}.self_attn.{k}_proj"
                d[k] = (mod.lora_A["default"].weight.detach().clone(), mod.lora_B["default"].weight.detach().clone(),
                    self.var[f"{pre}.lora_A.default.weight"], self.var[f"{pre}.lora_B.default.weight"])
            lora.append(d)
        head = self.model.base_model.model.lm_head.weight.detach()[self.ids]
        eye = torch.eye(head.shape[1], dtype=head.dtype, device=head.device)
        twin = LlamaCVP(llama, eye if hidden else head, lora, llama.layers[0].self_attn.q_proj.scaling["default"],
            llama.layers[0].self_attn.rotary_emb.inv_freq.to(self.device), attn_mode=attn_mode, swiglu=swiglu,
            rmsnorm=rmsnorm)
        assert_on_device({"twin": twin}, self.device)

        def f(input_ids, attention_mask, **temps):
            if not hidden:
                return twin(input_ids, attention_mask, **temps)
            t_logit = temps.pop("t_logit", None)
            x = twin(input_ids, attention_mask, **temps)
            return x, scale_var(linear_cvp(x, head), t_logit)
        return f


# ── BLoB: LoRA on TARGETS; only A is Bayesian, A ~ N(M, Omega^2) elementwise, Omega from the stored G ────────────

def omega(rho: torch.Tensor) -> torch.Tensor:
    """BLoB's posterior std of A from its stored G (`lora_A_rho`)."""
    return rho ** 2 if BAYES_EPS > 0 else torch.nn.functional.softplus(rho)


def load_blob_posterior(ckpt_dir: str):
    """(mean, var, rho) dicts keyed by the inner PEFT parameter names (`...q_proj.lora_A.default.weight`) of a BLoB
    save_pretrained checkpoint: var = Omega^2 for every lora_A, 0 for every lora_B."""
    from safetensors.torch import load_file
    sd = load_file(os.path.join(ckpt_dir, "adapter_model.safetensors"))
    if not all(k.startswith(OUTER) for k in sd):
        raise RuntimeError("unexpected key prefix; not a BLoB-wrapper save_pretrained checkpoint")
    sd = {k[len(OUTER):]: v for k, v in sd.items()}
    mean, var, rho = {}, {}, {}
    for k, v in sd.items():
        if k.endswith((".lora_A.weight", ".lora_B.weight")):
            name = k[:-len(".weight")] + ".default.weight"
            mean[name] = v
            if ".lora_B." in k:
                var[name] = torch.zeros_like(mean[name])
        elif k.endswith(".lora_A_rho"):
            name = k[:-len("_rho")] + ".default.weight"
            rho[name] = v
            var[name] = omega(v) ** 2
    if set(mean) != set(var):
        raise RuntimeError(f"lora_A without lora_A_rho: {sorted(set(mean) - set(var))[:4]}")
    return mean, var, rho


def load_means(model, mean) -> None:
    """Copy the posterior means into a PEFT model built with TARGETS / LORA_R / LORA_ALPHA."""
    params = dict(model.named_parameters())
    lora = {n for n in params if ".lora_A." in n or ".lora_B." in n}
    if lora != set(mean):
        raise RuntimeError(f"adapter mismatch: {sorted(lora ^ set(mean))[:4]}")
    with torch.no_grad():
        for n, v in mean.items():
            params[n].copy_(v.to(params[n].dtype))


def attach_flipout(model, rho):
    """Bind BLoB's own forward (and G) onto every PEFT LoRA layer (blob_linear_forward on lora.Linear,
    blob_8bitlinear_forward on an int8 base's Linear8bitLt); returns a setter for sampling on / off."""
    from modelwrappers.blob import blob_8bitlinear_forward, blob_linear_forward
    from peft.tuners.lora import Linear, LoraLayer
    from peft.tuners.lora.bnb import Linear8bitLt
    forwards = {Linear: blob_linear_forward, Linear8bitLt: blob_8bitlinear_forward}
    names = {id(m): n for n, m in model.named_modules()}
    mods = [m for m in model.modules() if isinstance(m, LoraLayer)]
    for m in mods:
        if type(m) not in forwards:
            raise RuntimeError(f"flipout attach: no BLoB forward for {type(m).__name__}")
        g = rho[f"{names[id(m)]}.lora_A.default.weight"]
        m.lora_A_rho = torch.nn.ParameterDict({"default": torch.nn.Parameter(g.to(m.lora_A["default"].weight),
            requires_grad=False)})
        m.bayes_eps, m.blobsample = BAYES_EPS, True
        m.forward = forwards[type(m)].__get__(m, m.__class__)

    def set_sampling(on: bool):
        for m in mods:
            m.blobsample = on
    return set_sampling


def blob_twin(model, mean, var, id_list, attn_mode, swiglu, rmsnorm):
    """(LlamaCVP with an identity head, the lm_head LoRA on the answer-token rows as a LoRALinearCVP): the twin
    gives the final-normed hidden state's moments, the head maps them to the answer logits."""
    llama = model.base_model.model.model
    lora = []
    for i in range(len(llama.layers)):
        d = {}
        for k in ("q", "v"):
            pre = f"base_model.model.model.layers.{i}.self_attn.{k}_proj"
            A, B = f"{pre}.lora_A.default.weight", f"{pre}.lora_B.default.weight"
            d[k] = (mean[A], mean[B], var[A], var[B])
        lora.append(d)
    w = llama.embed_tokens.weight
    eye = torch.eye(llama.config.hidden_size, dtype=w.dtype, device=w.device)
    twin = LlamaCVP(llama, eye, lora, llama.layers[0].self_attn.q_proj.scaling["default"],
        llama.layers[0].self_attn.rotary_emb.inv_freq.to(w.device), attn_mode=attn_mode, swiglu=swiglu,
        rmsnorm=rmsnorm)
    lm, pre = model.base_model.model.lm_head, "base_model.model.lm_head"
    A, B = f"{pre}.lora_A.default.weight", f"{pre}.lora_B.default.weight"
    head = LoRALinearCVP(lm.base_layer.weight.detach()[id_list], mean[A], mean[B][id_list], var[A], var[B][id_list],
        lm.scaling["default"])
    return twin, head


class FlipoutSampler:
    """BLoB's own MC draws, as its captures took them: the flipout forward (one Gaussian draw of every lora_A per
    forward pass, with random signs per token), from torch's generators (seed: torch.manual_seed). set_alpha(a)
    tempers the posterior (Omega = G^2 -> a Omega: G -> sqrt(a) G)."""

    def __init__(self, model, set_sampling):
        if BAYES_EPS <= 0:
            raise NotImplementedError("set_alpha needs Omega = G^2 (BAYES_EPS > 0)")
        self.mods = [m for m in model.modules() if hasattr(m, "lora_A_rho")]
        self.base = [m.lora_A_rho["default"].detach().clone() for m in self.mods]
        self.set_sampling = set_sampling

    def seed(self, seed: int) -> None:
        torch.manual_seed(seed)

    @contextmanager
    def draw(self):
        self.set_sampling(True)
        try:
            yield
        finally:
            self.set_sampling(False)

    def set_alpha(self, alpha: float) -> None:
        with torch.no_grad():
            for m, g in zip(self.mods, self.base):
                m.lora_A_rho["default"].copy_(g * math.sqrt(alpha))


class BlobNetwork(Network):
    """BLoB's 8-bit base dequantised, PEFT LoRA on TARGETS at the posterior means (A ~ N(M, Omega^2), B fixed),
    BLoB's flipout forward bound and off, BLoB's prompts (BlobPrompts), the twin with the lm_head LoRA
    (blob_twin)."""

    def __init__(self, task, seed, device, base=None):
        from peft import LoraConfig, get_peft_model
        from transformers import BitsAndBytesConfig
        self.device = device
        self.prompts = BlobPrompts(task, cpu=torch.device(device).type == "cpu")
        mean, var, rho = load_blob_posterior(os.path.join(BAYESIAN_PEFT, BLOB_CKPT.format(task=task, seed=seed)))
        base = dequantised_base(quantization_config=BitsAndBytesConfig(load_in_8bit=True)) if base is None else base()
        self.model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=LORA_R, lora_alpha=LORA_ALPHA,
            lora_dropout=0.0, target_modules=TARGETS))
        dtype = self.model.base_model.model.lm_head.lora_A["default"].weight.dtype
        self.mean, self.var, rho = ({k: v.to(device, dtype) for k, v in d.items()} for d in (mean, var, rho))
        load_means(self.model, self.mean)
        self.model.eval()
        self.set_sampling = attach_flipout(self.model, rho)
        self.set_sampling(False)
        self.ids = torch.as_tensor(self.prompts.target_ids.squeeze(-1), device=device)

    def sampler(self) -> FlipoutSampler:
        return FlipoutSampler(self.model, self.set_sampling)

    def map_logits(self, b):
        """BLoB's forward_logits for mcdataset: the last position only through lm_head (num_logits_to_keep = 1)."""
        out = self.model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], num_logits_to_keep=1)
        return out.logits[:, -1, self.ids].float()

    def head_spec(self) -> dict:
        """The lm_head answer rows: base W, the LoRA A's mean and variance (Omega^2), B (deterministic) and scaling."""
        lm, pre = self.model.base_model.model.lm_head, "base_model.model.lm_head"
        A, B = f"{pre}.lora_A.default.weight", f"{pre}.lora_B.default.weight"
        if self.var[B].any():
            raise RuntimeError("BLoB's lm_head lora_B has a variance: head_spec draws only A")
        arr = lambda t: t.detach().float().cpu().numpy()
        return {"head_w": arr(lm.base_layer.weight[self.ids]), "head_a_mean": arr(self.mean[A]),
            "head_a_var": arr(self.var[A]), "head_b": arr(self.mean[B][self.ids]),
            "head_scaling": float(lm.scaling["default"])}

    def twin(self, attn_mode, swiglu, rmsnorm, hidden=False):
        twin, head = blob_twin(self.model, self.mean, self.var, self.ids, attn_mode, swiglu, rmsnorm)
        assert_on_device({"twin": twin, "head": head}, self.device)

        def f(input_ids, attention_mask, **temps):
            t_logit = temps.pop("t_logit", None)
            x = twin(input_ids, attention_mask, **temps)
            out = head(x)
            out = out if t_logit is None else ParamPair(out.mean, out.var * t_logit)
            return (x, out) if hidden else out
        return f


NETWORKS = {"ivon_lora": IvonNetwork, "blob": BlobNetwork}   # adapters/llm.py's posterior -> its Network
