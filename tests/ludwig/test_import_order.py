import subprocess
import sys

import pytest


@pytest.mark.parametrize("module", ["ludwig.modules.loss_modules", "ludwig.modules.metric_modules", "ludwig.schema"])
def test_module_can_be_imported_first(module):
    # Circular imports only fail for some orders, and other tests have imported Ludwig already in this process.
    completed_process = subprocess.run([sys.executable, "-c", f"import {module}"], capture_output=True, text=True)
    assert completed_process.returncode == 0, completed_process.stderr
