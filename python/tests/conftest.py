import os
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _cli():
    path = os.environ.get("HODGE_CLI") or shutil.which("hodge-cli")
    return path if path and Path(path).exists() else None


@pytest.fixture
def cli():
    """The hodge-cli executable, or skip (CTest sets HODGE_CLI)."""
    path = _cli()
    if path is None:
        pytest.skip("hodge-cli not available (set HODGE_CLI)")
    return path
