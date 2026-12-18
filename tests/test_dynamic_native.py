"""Exercise the C++ controller with a fake RDK peer and no hardware."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_native_controller_transitions_and_limits(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    source = Path(__file__).parents[1] / "native/flexiv_rt_controller/test_dynamic_control.cpp"
    exe = tmp_path / "test_dynamic_control"
    subprocess.run(
        [compiler, "-std=c++20", "-Wall", "-Wextra", "-pthread", source, "-o", exe], check=True
    )
    subprocess.run([exe], check=True)
