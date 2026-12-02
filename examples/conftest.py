"""Make the example project runnable from a source checkout.

When trace-regress is installed, its pytest11 entry point registers the plugin.
When it is not (plain checkout), fall back to ../src and register it here.
"""

import sys
from importlib import metadata
from pathlib import Path

_installed = any(ep.name == "trace_regress"
                 for ep in metadata.entry_points(group="pytest11"))

if not _installed:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    pytest_plugins = ["trace_regress.plugin"]
