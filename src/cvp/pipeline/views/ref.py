"""The ref view: a model scored against its test reference of another draw count (MC-1024 beside MC-256).

The view is the model's own adapter with ref_draws set, so the test reference, its curve and its draws are the stored
test_ref_seed<N>_mc<D> files of the model's own folder, and the fits are the model's. Its reports are
<name>_ref<D> (views.report_name).

    uv run -m cvp.pipeline.run --view ref:1024 --models cifar10_resnet20_ivon --seeds 0 --steps score \\
        --methods hybrid --report hybrid
"""
import copy

from cvp.pipeline.config import REF_STREAM
from cvp.pipeline.views import View


def view(ad, arg: str):
    out = copy.copy(ad)
    out.view, out.ref_draws = View(f"ref{int(arg)}", True, REF_STREAM), int(arg)
    return out
