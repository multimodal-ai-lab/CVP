"""The model table: one row per model id, the only place a model is registered.

A row names the adapter family (module cvp.pipeline.adapters.<family>, built by its build(model, arg)), the seeds,
the paper CVP method's placement (cvp_placement), the MC draws of the train teacher and of the test reference, the train
teacher file the fits read, and whether the model has a held-out validation split (val_split).
reports.REPORT_DIRS, adapters.ids() / get() and the inventory's model lists derive from it; adapters.get sets the
seeds, cvp_placement, draws, teacher and val_split of every adapter from its row. A
row's id fields (IDS: dataset, arch, scope, posterior, group, short) give its id <dataset>_<arch>[_<scope>]_<posterior>
from the first four (Model.id, the row's key), label(model) its display name and short_label(model) its short name
in tables and figures; CNNS and SCRATCH15 list the from-scratch models in the paper's order. A model's folder
(report_dir) is results/<id>. Pure python: the LLM venvs import it through
cvp.evaluation.reports.

    from cvp.model_table import MODELS; MODELS["cifar10_resnet20_ivon"].report_dir
"""
from dataclasses import dataclass, replace

S_MC = 256                       # default MC draws of the train teacher and of the test reference


@dataclass(frozen=True)
class Model:
    family: str                  # the adapter module cvp.pipeline.adapters.<family>
    seeds: tuple
    arg: object = None           # the family's build(model, arg) argument
    cvp_placement: str = "all_sites"  # the paper CVP method's placement (placement.PLACEMENTS)
    teacher_draws: int = S_MC    # MC draws of the train teacher (capture's teacher step, the file names)
    ref_draws: int = S_MC        # MC draws of the test reference and its stored draws (file names)
    teacher: str | None = None   # the train teacher the fits read: a file name ({seed}) in the report dir; None: the
    #                              adapter's own file (adapter.own_teacher_path)
    val_split: bool = False      # a held-out labelled validation split the network never trained on (the fits with
    #                              fit data "val"; adapter.val_images); a trainval checkpoint generation has none
    dataset: str = ""            # the id fields (IDS): the dataset (DATASET_NAMES), the architecture (ARCH_NAMES), the
    arch: str = ""               # trained weights (all; last2: the last two blocks; lora: LoRA adapters) and the
    scope: str = "all"           # posterior (ivon / laplace / blob)
    posterior: str = "ivon"
    group: str = ""              # the plot group: scratch / vitb / vitb_last2 / vlm / laplace / llm
    short: str = ""              # the short name of the model's cluster jobs

    @property
    def init(self) -> str:
        """scratch (trained from scratch) or finetune, from the architecture."""
        return "finetune" if self.arch in FINETUNED else "scratch"

    @property
    def report_dir(self) -> str:
        """results/<id>, repo-relative: the model's folder (its reports, the pipeline's captures and fits)."""
        return f"results/{self.id}"

    @property
    def id(self) -> str:
        """<dataset>_<arch>[_<scope>]_<posterior>, the row's key in MODELS."""
        return "_".join([self.dataset, self.arch, *([self.scope] if self.scope != "all" else []), self.posterior])


S5 = tuple(range(5))
MODELS = {
    **{f"{d}_{m}_ivon": Model("cnn", S5, (d, m))
        for d in ("cifar10", "cifar100", "tinyimagenet") for m in ("resnet20", "preresnet110", "resnet18wide",
        "densenet121")},
    **{f"cifar100_{v}_ivon": Model("vit", S5, v, "layer_noattn") for v in ("vitti4", "vits4")},
    **{f"{s}_vitb16_ivon": Model("vitb", S5, f"{s}_full", val_split=True)
        for s in ("dtd", "resisc45", "isic2019", "eyepacs")},
    **{f"{s}_vitb16_last2_ivon": Model("vitb", S5, f"{s}_last2", val_split=True) for s in ("dtd", "resisc45")},
    "isic2019_resnet18_ivon": Model("medcnn", S5, "isic2019"),
    "imagenet_resnet50_ivon": Model("rn50", S5),
    "cifar10_vitsubtiny_ivon": Model("vit_calib", S5, cvp_placement="layer_noattn"),
    "cifar100_vitb16_ivon": Model("vit_calib", S5),
    "nlvr2_beit3_ivon": Model("vlm", (1, 2, 3, 4, 5)),
    "vqav2_vilt_ivon": Model("vlm", (1, 2, 3, 4, 5)),
    "vqav2_beit3_ivon": Model("vlm", (1, 2, 3)),
    "cifar100_vitb16_laplace": Model("laplace", (0, 1, 2)),
    "obqa_llama2_lora_ivon": Model("llm", (21, 42, 87)),
    "arcc_llama2_lora_ivon": Model("llm", (21, 42, 87)),
    "obqa_llama2_lora_blob": Model("llm", (1, 2, 3)),
    "arcc_llama2_lora_blob": Model("llm", (1, 2, 3)),
}

FINETUNED = ("vitb16", "beit3", "vilt", "llama2")   # the architectures fine-tuned from a pretrained network
IDS = {   # model -> (dataset, arch, scope, posterior, group, short)
    **{f"{d}_{m}_ivon": (d, m, "all", "ivon", "scratch", f"{s}_{a}_iv")
        for d, s in (("cifar10", "c10"), ("cifar100", "c100"), ("tinyimagenet", "tin"))
        for m, a in (("resnet20", "r20"), ("preresnet110", "pr110"), ("resnet18wide", "r18w"),
            ("densenet121", "d121"))},
    "cifar100_vitti4_ivon": ("cifar100", "vitti4", "all", "ivon", "scratch", "c100_vti4_iv"),
    "cifar100_vits4_ivon": ("cifar100", "vits4", "all", "ivon", "scratch", "c100_vs4_iv"),
    "dtd_vitb16_ivon": ("dtd", "vitb16", "all", "ivon", "vitb", "dtd_vb_iv"),
    "resisc45_vitb16_ivon": ("resisc45", "vitb16", "all", "ivon", "vitb", "rsc_vb_iv"),
    "isic2019_vitb16_ivon": ("isic2019", "vitb16", "all", "ivon", "vitb", "isic_vb_iv"),
    "eyepacs_vitb16_ivon": ("eyepacs", "vitb16", "all", "ivon", "vitb", "eye_vb_iv"),
    "dtd_vitb16_last2_ivon": ("dtd", "vitb16", "last2", "ivon", "vitb_last2", "dtd_vb_l2_iv"),
    "resisc45_vitb16_last2_ivon": ("resisc45", "vitb16", "last2", "ivon", "vitb_last2", "rsc_vb_l2_iv"),
    "isic2019_resnet18_ivon": ("isic2019", "resnet18", "all", "ivon", "scratch", "isic_r18_iv"),
    "imagenet_resnet50_ivon": ("imagenet", "resnet50", "all", "ivon", "scratch", "in_r50_iv"),
    "cifar10_vitsubtiny_ivon": ("cifar10", "vitsubtiny", "all", "ivon", "scratch", "c10_vsub_iv"),
    "cifar100_vitb16_ivon": ("cifar100", "vitb16", "all", "ivon", "vitb", "c100_vb_iv"),
    "nlvr2_beit3_ivon": ("nlvr2", "beit3", "all", "ivon", "vlm", "nlvr_b3_iv"),
    "vqav2_vilt_ivon": ("vqav2", "vilt", "all", "ivon", "vlm", "vqa_vilt_iv"),
    "vqav2_beit3_ivon": ("vqav2", "beit3", "all", "ivon", "vlm", "vqa_b3_iv"),
    "cifar100_vitb16_laplace": ("cifar100", "vitb16", "all", "laplace", "laplace", "c100_vb_lap"),
    "obqa_llama2_lora_ivon": ("obqa", "llama2", "lora", "ivon", "llm", "obqa_ll2_lo_iv"),
    "arcc_llama2_lora_ivon": ("arcc", "llama2", "lora", "ivon", "llm", "arcc_ll2_lo_iv"),
    "obqa_llama2_lora_blob": ("obqa", "llama2", "lora", "blob", "llm", "obqa_ll2_lo_blob"),
    "arcc_llama2_lora_blob": ("arcc", "llama2", "lora", "blob", "llm", "arcc_ll2_lo_blob"),
}
MODELS = {m: replace(row, **dict(zip(("dataset", "arch", "scope", "posterior", "group", "short"), IDS[m])))
    for m, row in MODELS.items()}
if wrong := {m: row.id for m, row in MODELS.items() if m != row.id}:
    raise ValueError(f"model table keys differ from their id fields (key: id): {wrong}")
CNNS = tuple(f"{d}_{a}_ivon" for d in ("cifar10", "cifar100", "tinyimagenet")
    for a in ("resnet20", "resnet18wide", "preresnet110", "densenet121"))   # the 12 IVON CNNs in the paper's order
SCRATCH15 = (*CNNS, "cifar100_vitti4_ivon", "cifar100_vits4_ivon", "imagenet_resnet50_ivon")   # the from-scratch
#                                                                                                group, paper order
DATASET_NAMES = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "tinyimagenet": "TinyImageNet", "dtd": "DTD",
    "resisc45": "RESISC45", "isic2019": "ISIC 2019", "eyepacs": "EyePACS", "imagenet": "ImageNet", "nlvr2": "NLVR2",
    "vqav2": "VQAv2", "obqa": "OpenBookQA", "arcc": "ARC-Challenge"}
ARCH_NAMES = {"resnet20": "ResNet-20", "preresnet110": "PreResNet-110", "resnet18wide": "ResNet-18 (wide)",
    "densenet121": "DenseNet-121", "vitti4": "ViT-Ti/4", "vits4": "ViT-S/4", "vitb16": "ViT-B/16",
    "resnet18": "ResNet-18", "resnet50": "ResNet-50", "vitsubtiny": "ViT", "beit3": "BEiT-3", "vilt": "ViLT",
    "llama2": "Llama-2-7B"}
SCOPE_NAMES = {"all": "", "last2": " (last two blocks)", "lora": " LoRA"}
POSTERIOR_NAMES = {"ivon": "", "laplace": " (Laplace)", "blob": " (BLoB)"}
DATASET_SHORT = {"cifar10": "C10", "cifar100": "C100", "tinyimagenet": "TIN"}   # short_label's names where they
ARCH_SHORT = {"resnet18wide": "ResNet-18w"}                                      # differ from the display names


def label(model: str) -> str:
    """The display name of a model, e.g. "CIFAR-10 ResNet-20", "DTD ViT-B/16 (last two blocks)",
    "OpenBookQA Llama-2-7B LoRA (BLoB)"."""
    row = MODELS[model]
    return (f"{DATASET_NAMES[row.dataset]} {ARCH_NAMES[row.arch]}{SCOPE_NAMES[row.scope]}"
        f"{POSTERIOR_NAMES[row.posterior]}")


def dataset_name(model: str) -> str:
    """The display name of the model's dataset, e.g. "CIFAR-10"."""
    return DATASET_NAMES[MODELS[model].dataset]


def arch_name(model: str) -> str:
    """The display name of the model's architecture, e.g. "ResNet-18 (wide)"."""
    return ARCH_NAMES[MODELS[model].arch]


def short_label(model: str) -> str:
    """The short name of the model's dataset and architecture in table rows and panel titles, e.g. "C10 ResNet-18w",
    "C100 ViT-B/16", "ImageNet ResNet-50" (scope and posterior left out)."""
    row = MODELS[model]
    return (f"{DATASET_SHORT.get(row.dataset, DATASET_NAMES[row.dataset])} "
        f"{ARCH_SHORT.get(row.arch, ARCH_NAMES[row.arch])}")
