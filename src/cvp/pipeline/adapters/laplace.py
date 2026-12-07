"""The KFAC Laplace ViT-B/16 on CIFAR-100: the spec CIFAR-100 model on the Laplace posterior, seeds 0-2.

The MAP is the AdamW checkpoint checkpoints/cifar100_vitb16_adamw/seed<N>/checkpoint.pt. The diagonal Sigma_W of
checkpoints/cifar100_vitb16_laplace/seed<N>/full_kron.pt fills the *_var parameters, which the twin propagates. The MC draws come from the KFAC factors
(posterior "kron": KronSampler.from_hess). The fit pool is n = 10000 stratified train images, split 80/20. The fits
live in results/cifar100_vitb16_laplace/tree: the every-layer CVP fit (124 scales) and Streamlining, lr 0.01, cap
20. The students are stored test predictives (student_run).
"""
import torch

from cvp.pipeline.adapters import spec_data as D
from cvp.pipeline.adapters.base import MCCapture
from cvp.pipeline.adapters.spec import SpecAdapter, SpecModel
from cvp.pipeline.config import REPO, sampler_rng

DIR = "results/cifar100_vitb16_laplace"   # the model folder: reports and test captures; tree/ the fits, layer_match/
LAPLACE = SpecModel(spec="calib_spec_cifar100", tree=f"{DIR}/tree",
    n_classes=100,
    test_captures=lambda s: (MCCapture((f"{DIR}/test_kron_seed{s}_mc256.npz",), 256, prefixes=False),),
    train_captures=lambda s: (MCCapture((f"{DIR}/layer_match/teacher_seed{s}_train_mc256_n20000_lmom_fp_spread_draws"
        ".npz",), 256),),
    reference_kind="pipeline", test="positional", draw_chunk=125, mc_batch=64, score_batch=64,
    pool=D.cifar100_pool, test_set=D.cifar100_test,
    twin_globals={"VARIANCE_SOURCE": "laplace"})   # the MAP and Sigma_W: the twin's MAP_ROOT / LAPLACE_TEMPLATE
HESS = "checkpoints/cifar100_vitb16_laplace/seed{s}/full_kron_hess.pt"
STUDENT_KIND = {"bdk": "softmax", "ledd": "gauss_ledd_norm", "pend2": "dirichlet_official"}   # method -> run kind
# the stored students' log-name pattern, the L-EDD head lr, the LoRA lr and Proxy-EnD2's LoRA lr
STUDENT_NAME = "c100_lora_distill_train_all_r16_n10000{stu}_p20k{lr}_e100_es10k_t{sampler}"
HEAD_LR, LORA_LR, DIROF_LR = 1e-4, 1e-4, 3e-4
GAUSS_HEAD_LR = 1e-3   # the students' default head lr: a log name names another head lr (_hlr<lr>)


class LaplaceAdapter(SpecAdapter):
    posterior = "kron"

    def __init__(self, model: str):
        super().__init__(model, LAPLACE)

    def checkpoint(self, seed: int):
        return REPO / HESS.format(s=seed)

    def sampler(self, post, dev: torch.device, rng: str | None = None):
        """A KronSampler on the KFAC factors and the harvested diagonal; rng "counter" (None:
        config.sampler_rng()): KronSampler's counter mode (the same draws on every device)."""
        from cvp.models.loaders import vit_v4_key_to_v5
        from cvp.sampling.kron_sampler import KronSampler
        rename = lambda n: vit_v4_key_to_v5(n.removeprefix("net."))   # the Laplace fit wraps the v4-named HF ViT
        return KronSampler.from_hess(post.model, str(REPO / HESS.format(s=post.seed)), rename, dev, post.variances,
            rng or sampler_rng())

    def twin_sampler(self, twin, variances: dict, seed: int, dev: torch.device):
        """A KronSampler on the twin's mean parameters (convert_hf.ViTSites: the HF names without "vit." and "mlp.",
        under the twin's "net."); from_hess checks the implied diagonal against the twin's variances."""
        from cvp.models.loaders import vit_v4_key_to_v5
        from cvp.sampling.kron_sampler import KronSampler
        rename = lambda n: "net." + vit_v4_key_to_v5(n.removeprefix("net.")).removeprefix("vit.").replace(".mlp.", ".")
        return KronSampler.from_hess(twin, str(REPO / HESS.format(s=seed)), rename, dev, variances, sampler_rng())

    def student_run(self, seed: int, method: str) -> str:
        """The log name distill_lora_cifar100.py gave the student on the Laplace posterior."""
        kind = STUDENT_KIND[method]
        stu = ("" if kind == "softmax" else f"_stu{kind}") + (f"_hlr{HEAD_LR:g}" if kind.startswith("gauss")
            and HEAD_LR != GAUSS_HEAD_LR else "")
        lr = f"_lr{DIROF_LR:g}" if kind == "dirichlet_official" and DIROF_LR != LORA_LR else ""
        return STUDENT_NAME.format(stu=stu, lr=lr, sampler=self.posterior)

    def student_net(self, seed: int, dev: torch.device):
        """The students adapt the AdamW MAP (CHECKPOINT_ROOT points at it while the net is built); the spec's
        default root is the IVON mean network."""
        root = self.T.CHECKPOINT_ROOT
        self.T.CHECKPOINT_ROOT = self.T.MAP_ROOT
        try:
            return super().student_net(seed, dev)
        finally:
            self.T.CHECKPOINT_ROOT = root

    def load(self, seed: int, dev: torch.device):
        net, post = super().load(seed, dev)
        post.seed = seed   # the KFAC factors are per seed
        return net, post


def build(model: str, arg) -> LaplaceAdapter:
    return LaplaceAdapter(model)
