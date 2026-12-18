"""Check the native report and Python reader together, without an RDK connection."""

import shutil
import subprocess
import time
from pathlib import Path

import pytest

from dual_flexiv_control.run_reports import read_report


def test_native_coefficients_round_trip(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    include = Path(__file__).parents[1] / "native/flexiv_rt_controller"
    exe = tmp_path / "write_report"
    subprocess.run(
        [compiler, "-std=c++20", f"-I{include}", "-x", "c++", "-", "-o", exe],
        input="""
            #include "control_report.hpp"
            int main(int, char** argv) {
                WriteControlReport(argv[1], 12345678901234567LL, {1211.3, 4096.0},
                    {1211.3 / 3, 4096.0 / 3}, {0.8, 0.9}, 1.5, 2.0);
            }
        """,
        text=True,
        check=True,
    )
    path = tmp_path / "run/reports/right.json"
    # An unwritable report must leave control operational.
    result = subprocess.run([exe, path], text=True, capture_output=True, check=True)
    assert "Cannot save control report" in result.stderr
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    start = time.time()
    subprocess.run([exe, path], check=True)
    report = read_report(tmp_path, "run", "right", since_ts=start)
    assert report is not None
    assert report.pop("ts") <= time.time()
    assert report == {
        "backend": "native",
        "timestamp_ns": 12345678901234567,
        "K_q_nom": [1211.3, 4096.0],
        "K_q": [1211.3 / 3, 4096.0 / 3],
        "Z_q": [0.8, 0.9],
        "max_joint_vel": 1.5,
        "max_joint_acc": 2.0,
    }
    assert not path.with_suffix(".json.tmp").exists()
