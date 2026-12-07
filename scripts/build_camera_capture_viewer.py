"""Build the localhost review data for the latest completed capture of each pose."""
from pathlib import Path
import hashlib
import json
import shutil

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT/'sites/replug-first-frames/dist'
POLYGONS = {
    'static_left': [(795,0),(1200,0),(1200,105),(1110,155),(1020,105),(965,100),(920,250),(800,270)],
    'static_right': [(475,0),(880,0),(900,105),(810,155),(740,105),(650,110),(640,265),(550,270),(540,110)],
}


def feature_alignment(folder, view):
    reference = cv2.imread(str(folder/f'{view}_reference.png'))
    live = cv2.imread(str(folder/f'{view}.png'))
    mask = np.zeros(reference.shape[:2],np.uint8)
    cv2.fillPoly(mask,[np.array(POLYGONS[view],np.int32)],255)
    sift = cv2.SIFT_create(contrastThreshold=.015)
    a,da = sift.detectAndCompute(cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY),mask)
    b,db = sift.detectAndCompute(cv2.cvtColor(live,cv2.COLOR_BGR2GRAY),mask)
    if da is None or db is None or len(db)<2:
        return None
    matches = [x for x,y in cv2.BFMatcher().knnMatch(da,db,k=2)
               if x.distance<.7*y.distance and np.linalg.norm(np.array(a[x.queryIdx].pt)-b[x.trainIdx].pt)<100]
    if len(matches)<6:
        return None
    aa = np.float32([a[x.queryIdx].pt for x in matches])
    bb = np.float32([b[x.trainIdx].pt for x in matches])
    matrix,inliers = cv2.estimateAffinePartial2D(aa,bb,method=cv2.RANSAC,ransacReprojThreshold=1.5,maxIters=10000)
    if matrix is None or inliers.sum()<6:
        return None
    keep = inliers.ravel().astype(bool)
    delta = bb[keep]-aa[keep]
    return dict(matches=len(matches),inliers=int(keep.sum()),
        median_dx_px=float(np.median(delta[:,0])),median_dy_px=float(np.median(delta[:,1])),
        median_displacement_px=float(np.median(np.linalg.norm(delta,axis=1))),
        rotation_deg=float(np.degrees(np.arctan2(matrix[1,0],matrix[0,0]))),scale=float(np.linalg.norm(matrix[:,0])),
        median_fit_residual_px=float(np.median(np.linalg.norm(aa[keep]@matrix[:,:2].T+matrix[:,2]-bb[keep],axis=1))),
        reference_points=aa[keep].tolist(),live_points=bb[keep].tolist(),
        note='Local rigid-feature fit; not a whole-image registration or 3D calibration')


def main():
    latest = {}
    for path in sorted((ROOT/'outputs/replug_camera_live').glob('*/run.json')):
        run = json.loads(path.read_text())
        if run['status'] != 'completed':
            continue
        for c in run['captures']:
            if c.get('gripper_after') is not None:
                latest[c['pose_id']] = (path.parent,run,c)
    data = []
    for pose_id,(folder,run,capture) in sorted(latest.items()):
        source = folder/pose_id
        relative = Path('assets/live-capture')/folder.name/pose_id
        dest = SITE/relative
        dest.mkdir(parents=True,exist_ok=True)
        alignment = {}
        for view,box in [('static_left',(770,0,1220,350)),('static_right',(460,0,910,350))]:
            assert hashlib.sha256((source/f'{view}.png').read_bytes()).hexdigest() == capture['images'][view]['sha256']
            for suffix in ('','_reference'):
                filename = f'{view}{suffix}.png'
                shutil.copy2(source/filename,dest/filename)
                Image.open(source/filename).crop(box).save(dest/filename.replace('.png','_detail.png'))
            alignment[view] = feature_alignment(source,view)
        shutil.copy2(source/'capture.json',dest/'capture.json')
        encoded = json.dumps(alignment,indent=2)+'\n'
        (source/'robot_feature_alignment.json').write_text(encoded)
        (dest/'robot_feature_alignment.json').write_text(encoded)
        data.append(dict(run_id=folder.name,capture=capture,camera=run['camera'],alignment=alignment,asset_base=str(relative)))
        print(pose_id,{v:None if a is None else {k:round(a[k],3) for k in ('median_dx_px','median_dy_px','median_displacement_px')} for v,a in alignment.items()})
    (SITE/'live-capture-data.js').write_text('window.LIVE_CAPTURES = '+json.dumps(data)+';\n')
    publish_visual_assets()


def publish_visual_assets():
    """Keep every generated capture visual accessible from the local website."""
    source_root = ROOT/'outputs/replug_camera_live'
    asset_root = SITE/'assets/capture-archive'
    assets = []
    for source in sorted(source_root.rglob('*')):
        if not source.is_file() or source.suffix.lower() not in {'.png','.jpg','.jpeg','.webp','.svg'}:
            continue
        relative = source.relative_to(source_root)
        dest = asset_root/relative
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists() or source.stat().st_mtime_ns != dest.stat().st_mtime_ns or source.stat().st_size != dest.stat().st_size:
            shutil.copy2(source,dest)
        assets.append(dict(name=str(relative),url=str(dest.relative_to(SITE))))
    (SITE/'capture-assets-data.js').write_text('window.CAPTURE_ASSETS = '+json.dumps(assets)+';\n')
    print(f'Published {len(assets)} capture visuals to the localhost asset gallery.')


if __name__ == '__main__':
    main()
