"""Start the packaged stdio server with the same Python environment and capture store."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

from ._version import __version__
from .file_viewer import workspace_docs


def serve(store: Path) -> int:
    server = workspace_docs() / "designs/trials/mcp/server.mjs"
    env = {
        **os.environ,
        "MODEL_PLAN_PYTHON": os.environ.get("MODEL_PLAN_PYTHON") or sys.executable,
        "MODEL_PLAN_STORE": str(store.expanduser().resolve()),
        "MODEL_PLAN_VERSION": __version__,
        "MODEL_PLAN_WORKDIR": os.getcwd(),
    }
    try:
        from nodejs_wheel import node
    except ImportError:
        executable = shutil.which("node")
        if not executable:
            raise RuntimeError("Install Node.js 22+ or install Model Plan with the mcp extra.")
        version = subprocess.check_output([executable, "--version"], text=True).strip()
        if int(version.lstrip("v").split(".")[0]) < 22:
            raise RuntimeError(f"Found Node.js {version}. Install Node.js 22+ or the mcp extra.")
        return subprocess.call([executable, str(server)], env=env)
    return node([str(server)], env=env)
