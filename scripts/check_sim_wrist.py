"""Compare ideal static flange loads to saved Flexiv payload calibration samples."""

import argparse
import json
from pathlib import Path

import numpy as np

from dual_flexiv_control.real2sim.dynamics import ArmDynamics, controller_world_from_base
from dual_flexiv_control.tools.kinematics import ArmKinematics


def compare(directory):
    report = json.loads((directory / "report.json").read_text())
    serial = report["robot"]["serial"]
    side = {"Rizon4s-062837": "right", "Rizon4s-062841": "left"}[serial]
    kin = ArmKinematics()
    arm = ArmDynamics(side, kin, np.eye(4), np.eye(4), .01, serial=serial,
                      world_from_base=controller_world_from_base(side))
    fit = report["fit"]
    bias = np.r_[fit["force_offset_n"], fit["moment_offset_nm"]]
    with np.load(directory / "samples.npz", allow_pickle=False) as data:
        static = data["phase"] == report["acquisition"]["phase_codes"]["static"]
        poses, q, raw = data["pose_index"][static], data["q"][static], data["ft_sensor_raw"][static]
    if not len(poses):
        raise ValueError(f"no static samples in {directory}")
    residuals = []
    for pose in np.unique(poses):
        joints = q[poses == pose].mean(axis=0)
        prediction = arm.sample(joints, np.zeros(7), np.zeros(7), kin.fk(joints), np.zeros(6))
        residuals.append(raw[poses == pose].mean(axis=0) - prediction["ft_sensor_raw"])

    def rms(values):
        force, torque = np.sqrt(np.mean(np.sum(values.reshape(-1, 2, 3)**2, axis=2), axis=0))
        return {"force_N": round(float(force), 4), "moment_Nm": round(float(torque), 4)}

    errors = np.array(residuals)
    return {"run": directory.name, "side": side, "poses": len(errors), "dynamics": arm.report,
            "raw_rms": rms(errors), "offset_corrected_rms": rms(errors - bias)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Payload calibration directories")
    for run in parser.parse_args().runs:
        print(json.dumps(compare(run), allow_nan=False))
