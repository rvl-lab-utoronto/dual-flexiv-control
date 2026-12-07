"""Offline sustained-motion checks for recorded camera reference frames."""
import numpy as np

SIGNALS = ('q', 'dq', 'eef', 'eef_vel', 'gripper')
COLUMNS = ['frame_index', 'timestamp', 'observation.state'] + [f'viz.right.{s}' for s in SIGNALS] + [f'viz_meta.right.{s}.{f}' for s in SIGNALS for f in ('valid', 'timestamp_ns')]
CRITERIA = dict(window_frames=9, min_window_duration_s=.5, tcp_linear_peak_mm_s=10,
                tcp_angular_peak_deg_s=1, joint_peak_deg_s=2,
                gripper_max_width_range_mm=.5, tcp_max_drift_mm=1,
                tcp_max_rotation_drift_deg=.5, gripper_moving=False)


def check_window(frames, center, fps=15):
    """Return metrics for a passing nine-frame window, otherwise None.

    Limits apply to recorded samples, not unobserved motion between samples.
    Source clocks are checked for progress; camera/source clock synchronization
    is not established by this test.
    """
    if center < 4 or center + 4 >= len(frames):
        return None
    block = frames[center-4:center+5]
    idx = frames[center]['frame_index']
    if [r['frame_index'] for r in block] != list(range(idx-4, idx+5)):
        return None
    t = np.array([r['timestamp'] for r in block], dtype=float)
    if not np.isfinite(t).all() or t[-1]-t[0] < .5 or not np.allclose(np.diff(t), 1/fps, atol=1e-4, rtol=0):
        return None
    arrays = {}
    for sig, size in zip(SIGNALS, (7, 7, 7, 6, 3)):
        if any(r[f'viz_meta.right.{sig}.valid'] != 1 for r in block):
            return None
        a = np.array([r[f'viz.right.{sig}'] for r in block], dtype=float)
        if a.shape != (9, size) or not np.isfinite(a).all():
            return None
        arrays[sig] = a
        ts = np.array([r[f'viz_meta.right.{sig}.timestamp_ns'] for r in block], dtype=np.int64)
        if np.any(ts <= 0) or np.any(np.diff(ts) < 0) or len(set(ts)) < 5 or (ts[-1]-ts[0])/1e9 < .4:
            return None
    state = np.array([r['observation.state'] for r in block], dtype=float)
    if state.shape != (9,14) or not np.isfinite(state).all() or not np.allclose(state[:,7:14], arrays['q'], atol=1e-6, rtol=0):
        return None
    v, dq, g, eef = (arrays[s] for s in ('eef_vel','dq','gripper','eef'))
    lin = float(np.linalg.norm(v[:,:3], axis=1).max()*1000)
    ang = float(np.degrees(np.linalg.norm(v[:,3:], axis=1).max()))
    joint = float(np.degrees(np.abs(dq).max()))
    width_range = float(np.ptp(g[:,0])*1000)
    drift = float(np.linalg.norm(eef[:,:3]-eef[4,:3], axis=1).max()*1000)
    norm = np.linalg.norm(eef[:,3:],axis=1)
    if np.any(abs(norm-1) > .01):
        return None
    quat = eef[:,3:]/norm[:,None]
    rot = float(np.degrees(2*np.arccos(np.clip(abs(quat@quat[4]),0,1))).max())
    if lin > 10 or ang > 1 or joint > 2 or np.any(g[:,2] != 0) or width_range > .5 or drift > 1 or rot > .5:
        return None
    return dict(window_start_frame=idx-4, window_end_frame=idx+4,
                window_duration_s=float(t[-1]-t[0]), samples=9,
                tcp_linear_peak_mm_s=lin, tcp_angular_peak_deg_s=ang,
                joint_peak_deg_s=joint, tcp_drift_from_reference_max_mm=drift,
                tcp_rotation_from_reference_max_deg=rot,
                gripper_width_range_mm=width_range,
                gripper_force_peak_n=float(abs(g[:,1]).max()),
                open_unloaded=bool(np.all(g[:,0] >= .085) and np.all(abs(g[:,1]) <= 3)))
