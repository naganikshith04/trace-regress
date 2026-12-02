import os

import pytest

pytest_plugins = ["pytester"]


def pytest_collection_modifyitems(config, items):
    if os.environ.get("TRACE_REGRESS_LIVE") == "1":
        return
    skip = pytest.mark.skip(reason="live test: set TRACE_REGRESS_LIVE=1 with Ollama running")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)
