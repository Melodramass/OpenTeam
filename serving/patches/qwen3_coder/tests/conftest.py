"""Load the stock and patched Qwen3-Coder detectors side by side.

Inside the SGLang image the real `sglang` package provides the base classes. Elsewhere the vendored copies
of SGLang v0.5.23's function_call support modules are used, with stubs for the two protocol/environ imports.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
PATCH_DIR = HERE.parent

try:
    import sglang.srt.function_call.base_format_detector  # noqa: F401

    SGLANG_SOURCE = "installed"
except Exception:
    for name in [m for m in sys.modules if m == "sglang" or m.startswith("sglang.")]:
        del sys.modules[name]
    sys.path.insert(0, str(HERE / "vendor"))
    import sglang.srt.function_call.base_format_detector  # noqa: F401

    SGLANG_SOURCE = "vendored v0.5.23"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ORIG = _load("q3c_orig", PATCH_DIR / "qwen3_coder_detector_v0.5.23_orig.py")
PATCHED = _load("q3c_patched", PATCH_DIR / "qwen3_coder_detector.py")


def pytest_report_header(config):
    return f"sglang base classes: {SGLANG_SOURCE}; patch {PATCHED.PATCH_VERSION}"


@pytest.fixture
def orig_cls():
    return ORIG.Qwen3CoderDetector


@pytest.fixture
def patched_cls():
    return PATCHED.Qwen3CoderDetector
