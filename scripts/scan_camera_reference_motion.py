"""Scan Replug demos 0–69 offline for sustained low-motion references."""
import json
from pathlib import Path
import pyarrow.parquet as pq
from camera_reference_motion import COLUMNS, CRITERIA, check_window

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT/'datasets/dfc/replug'
OUTPUT = ROOT/'outputs/replug_camera_reference'


def main():
    info = json.loads((DATASET/'meta/info.json').read_text())
    meta = {}
    for path in sorted((DATASET/'meta/episodes').rglob('*.parquet')):
        for row in pq.read_table(path).to_pylist():
            meta[row['episode_index']] = row
    candidates, episodes = [], []
    for ep in range(70):
        m = meta[ep]
        path = DATASET/info['data_path'].format(chunk_index=m['data/chunk_index'], file_index=m['data/file_index'])
        rows = pq.read_table(path, columns=COLUMNS, filters=[('episode_index','=',ep)]).to_pylist()
        rows.sort(key=lambda r:r['frame_index'])
        passing = []
        for i in range(4, len(rows)-4):
            metrics = check_window(rows,i,info['fps'])
            if metrics:
                passing.append((metrics['tcp_linear_peak_mm_s']+5*metrics['tcp_angular_peak_deg_s'],i,metrics))
        picked = []
        for _,i,metrics in sorted(passing):
            if any(abs(i-j)<15 for j in picked):
                continue
            picked.append(i)
            row = rows[i]
            candidates.append(dict(episode=ep, frame=row['frame_index'], time_s=row['timestamp'],
                                   motion_check=metrics, gripper_width_m=row['viz.right.gripper'][0],
                                   gripper_force_n=row['viz.right.gripper'][1]))
        episodes.append(dict(episode=ep, passing_center_frames=len(passing), review_candidates=len(picked)))
    report = dict(criteria=CRITERIA, episodes=episodes, total_passing_frames=sum(e['passing_center_frames'] for e in episodes), candidates=candidates)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    (OUTPUT/'sustained_motion_scan.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(total_passing_frames=report['total_passing_frames'], candidates=candidates),indent=2))


if __name__ == '__main__':
    main()
