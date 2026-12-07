"""Offline reference selection must reject brief spikes and unreliable telemetry."""
import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('camera_reference_motion', Path(__file__).resolve().parents[1]/'scripts/camera_reference_motion.py')
motion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(motion)


def quiet_rows():
    rows = []
    for i in range(9):
        row = dict(frame_index=i, timestamp=i/15)
        for sig, value in {'q':[0.]*7, 'dq':[.001]*7, 'eef':[0.,0.,0.,1.,0.,0.,0.], 'eef_vel':[.001,0.,0.,0.,0.,0.], 'gripper':[.1,0.,0.]}.items():
            row[f'viz.right.{sig}'] = value
            row[f'viz_meta.right.{sig}.valid'] = 1
            row[f'viz_meta.right.{sig}.timestamp_ns'] = 1_000_000_000+round(i/15*1e9)
        row['observation.state'] = [0.]*14
        rows.append(row)
    return rows


def test_quiet_window_passes():
    result = motion.check_window(quiet_rows(),4)
    assert result['tcp_linear_peak_mm_s'] == pytest.approx(1)
    assert result['window_duration_s'] == pytest.approx(8/15)
    assert result['open_unloaded']


@pytest.mark.parametrize('problem', ['linear_spike','angular_spike','joint_spike','moving_gripper','width_drift','pose_drift','nan','invalid','frozen','missing_frame','missing_time','mismatched_q'])
def test_bad_window_rejected(problem):
    rows=quiet_rows()
    # Corrupt a neighboring sample while leaving the center quiet.
    r=rows[1]
    if problem=='linear_spike': r['viz.right.eef_vel'][0]=.011
    if problem=='angular_spike': r['viz.right.eef_vel'][3]=.02
    if problem=='joint_spike': r['viz.right.dq'][0]=.04
    if problem=='moving_gripper': r['viz.right.gripper'][2]=1
    if problem=='width_drift': r['viz.right.gripper'][0]=.099
    if problem=='pose_drift': r['viz.right.eef'][0]=.002
    if problem=='nan': r['viz.right.eef'][0]=float('nan')
    if problem=='invalid': r['viz_meta.right.eef_vel.valid']=0
    if problem=='frozen':
        for x in rows: x['viz_meta.right.eef_vel.timestamp_ns']=1_000_000_000
    if problem=='missing_frame': r['frame_index']=0
    if problem=='missing_time': r['timestamp']=0
    if problem=='mismatched_q': r['observation.state'][7]=.1
    assert motion.check_window(rows,4) is None


def test_incomplete_window_rejected():
    assert motion.check_window(quiet_rows(),2) is None
