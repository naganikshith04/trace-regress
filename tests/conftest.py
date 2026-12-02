import os
import sys
from pathlib import Path

import pytest

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

pytest_plugins = ["pytester"]


def pytest_collection_modifyitems(config, items):
    if os.environ.get("TRACE_REGRESS_LIVE") == "1":
        return
    skip = pytest.mark.skip(reason="live test: set TRACE_REGRESS_LIVE=1 with Ollama running")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)
