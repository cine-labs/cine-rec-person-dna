"""The layer API comes from cre, and a mismatch fails loudly."""

import subprocess
import sys
import textwrap

import pytest

from cine_rec_engine.layers import api as engine_api
from cine_rec_person_dna import LAYER, _api


def run_isolated(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)],
                          capture_output=True, text=True, timeout=120)


def test_the_types_are_the_engines_own():
    for name in ("EmbeddingSpace", "Entity", "FeatureSpec", "Job", "MediaKey", "Migration",
                 "Recalled"):
        assert getattr(_api, name) is getattr(engine_api, name), name
    assert _api.API_VERSION == engine_api.API_VERSION == _api.SUPPORTED_API_VERSION


def test_the_layer_declares_the_api_it_was_written_for():
    assert LAYER.api_version == _api.SUPPORTED_API_VERSION


def test_another_api_version_is_refused():
    with pytest.raises(_api.LayerApiMismatch, match="layer API 2"):
        _api.check_api_version(_api.SUPPORTED_API_VERSION + 1)


def test_import_fails_when_the_engine_speaks_another_api():
    proc = run_isolated(f"""
        import cine_rec_engine.layers.api as api
        api.API_VERSION = {_api.SUPPORTED_API_VERSION + 1}
        import cine_rec_person_dna
    """)
    assert proc.returncode != 0
    assert "LayerApiMismatch" in proc.stderr
    assert f"speaks layer API {_api.SUPPORTED_API_VERSION + 1}" in proc.stderr


def test_import_fails_without_the_engine():
    proc = run_isolated("""
        import sys

        class NoEngine:
            def find_spec(self, name, path=None, target=None):
                if name == "cine_rec_engine" or name.startswith("cine_rec_engine."):
                    raise ModuleNotFoundError(f"No module named {name!r}", name=name)
                return None

        sys.meta_path.insert(0, NoEngine())
        import cine_rec_person_dna
    """)
    assert proc.returncode != 0
    assert "needs cine-rec-engine>=1.4,<2" in proc.stderr
