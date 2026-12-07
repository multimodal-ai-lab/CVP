"""Fixtures shared by the pipeline tests."""
import pytest


@pytest.fixture(autouse=True)
def provenance_root(tmp_path, monkeypatch):
    """A test's tmp_path is the repo root of the provenance records it writes (provenance.rel refuses a path outside
    the workspace)."""
    from cvp.pipeline import provenance as PV
    monkeypatch.setattr(PV, "REPO", tmp_path)


@pytest.fixture
def keep_config():
    """The adapters' configure leaves process settings (map fields, chunk sizes) that later tests do not reset: restore."""
    from cvp.models.cvp.config import config as cvp_config
    old = dict(vars(cvp_config))
    yield
    vars(cvp_config).clear()
    vars(cvp_config).update(old)
