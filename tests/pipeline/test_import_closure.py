"""CPU: no module under src/ imports from experiments/ or scripts/ or changes sys.path (a text scan, so imports
inside functions count too), the capture streams match the stored captures, and the LLM network module stays light.
"""
import re
import subprocess
import sys

import pytest

from cvp.pipeline.config import REPO


def test_capture_streams_match_the_stored_captures():
    """The stored native captures were drawn on streams 0 (teacher), 1 (reference) and 2 (curve) at S_MC 256."""
    from cvp.pipeline import config
    from cvp.pipeline.adapters.base import S_MC
    assert (config.TEACHER_STREAM, config.REF_STREAM, config.CURVE_STREAM, S_MC) == (0, 1, 2, 256)
    assert config.batch_seed(config.CURVE_STREAM, 7) == 2 * 1_000_003 + 7


def test_src_leaves_sys_path_alone():
    """No module under src/ imports from experiments/ or scripts/, or inserts into, appends to or replaces
    sys.path."""
    outside = re.compile(r"^\s*(from|import)\s+(experiments|scripts)\b")
    change = re.compile(r"sys\.path\s*(\.(insert|append|extend)\b|\[|\+?=)")
    lines = [(f"{f.relative_to(REPO)}:{i}", line) for f in sorted((REPO / "src").rglob("*.py"))
        for i, line in enumerate(f.read_text().splitlines(), 1)]
    imports = [at for at, line in lines if outside.match(line)]
    assert imports == [], f"experiments/ or scripts/ imported in {imports}"
    changes = [at for at, line in lines if change.search(line)]
    assert changes == [], f"sys.path changed in {changes}"


@pytest.mark.slow
def test_llm_network_module_stays_light():
    """The LLM venvs (Python 3.10, their own transformers) import cvp.models.llm_lora: it must not pull the VLM
    model modules through a package init."""
    code = "import sys, cvp.models.llm_lora; print(sorted(m for m in sys.modules if m.startswith('cvp.models.')))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert "cvp.models.twins.beit3" not in out and "cvp.models.twins.vilt" not in out, out
