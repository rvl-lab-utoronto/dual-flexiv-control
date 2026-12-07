"""Compare rigid gripper appearance after registration using ONLY camera-mount features.

The registration is a local 2D similarity, not a 3D camera calibration. Residual
body differences can include parallax, lighting, loading, or mounting changes.
"""
from pathlib import Path
import json
import cv2
import numpy as np
from PIL import Image, ImageDraw
from build_camera_capture_viewer import SITE, ROOT, publish_visual_assets

OUTPUT=ROOT/'outputs/replug_camera_live/mount_hypothesis'
REGIONS={
 'static_left':dict(mount=(1000,0,1220,155),body=(790,100,990,255),context=(770,0,1220,350)),
 'static_right':dict(mount=(710,0,900,155),body=(535,100,690,255),context=(460,0,910,350)),
}


def register_mount(a,b,box):
 mask=np.zeros(a.shape[:2],np.uint8);x,y,r,d=box;mask[y:d,x:r]=255
 sift=cv2.SIFT_create(nOctaveLayers=5,contrastThreshold=.005,edgeThreshold=15)
 ka,da=sift.detectAndCompute(cv2.cvtColor(a,cv2.COLOR_BGR2GRAY),mask)
 kb,db=sift.detectAndCompute(cv2.cvtColor(b,cv2.COLOR_BGR2GRAY),mask)
 if da is None or db is None or len(db)<2:raise ValueError('Insufficient mount texture')
 matcher=cv2.BFMatcher();pairs=matcher.knnMatch(da,db,k=2);reverse=matcher.match(db,da)
 good=[p for p,q in pairs if p.distance<.85*q.distance and reverse[p.trainIdx].trainIdx==p.queryIdx]
 aa=np.float32([ka[m.queryIdx].pt for m in good]);bb=np.float32([kb[m.trainIdx].pt for m in good])
 if len(good)<6:raise ValueError('Insufficient mount matches')
 matrix,inliers=cv2.estimateAffinePartial2D(aa,bb,method=cv2.RANSAC,ransacReprojThreshold=2,maxIters=10000)
 if matrix is None or inliers.sum()<6:raise ValueError('Insufficient consistent mount matches')
 keep=inliers.ravel().astype(bool)
 unique=len(np.unique(np.round(aa[keep],0),axis=0))
 error=np.linalg.norm(aa[keep]@matrix[:,:2].T+matrix[:,2]-bb[keep],axis=1)
 shifted=cv2.warpAffine(b,cv2.invertAffineTransform(matrix),(a.shape[1],a.shape[0]))
 support=aa[keep];centre=support.mean(axis=0);displacement=centre@matrix[:,:2].T+matrix[:,2]-centre
 metadata=dict(matches=len(good),inliers=int(keep.sum()),unique_reference_features=unique,
  confidence='limited' if unique<10 else 'usable',
  mount_fit_median_residual_px=float(np.median(error)),
  reference_to_live_matrix=matrix.tolist(),reference_points=aa[keep].tolist(),live_points=bb[keep].tolist(),
  projected_rotation_deg=float(np.degrees(np.arctan2(matrix[1,0],matrix[0,0]))),
  scale=float(np.linalg.norm(matrix[:,0])),mount_center_displacement_px=displacement.tolist())
 match_img=cv2.drawMatches(a,ka,b,kb,[m for m,k in zip(good,keep) if k],None,flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
 return shifted,metadata,match_img


def silhouette_check(a,b,box):
 # A descriptive edge check, not a rotation estimator. Measure the two outer
 # dark-body edges at the same reference-image rows, after mount registration.
 # Repeat at three brightness thresholds to expose sensitivity to lighting.
 x,y,r,d=box
 results=[]
 for threshold in (50,65,80):
  pairs=[]
  for row in range(y+20,min(d-20,y+120)):
   endpoints=[]
   for im in (a,b):
    values=cv2.cvtColor(im[row:row+1,x:r],cv2.COLOR_BGR2GRAY).ravel()<threshold
    positions=np.flatnonzero(values)
    if len(positions)<25 or positions[0]<3 or positions[-1]>r-x-4:break
    endpoints.append((float(positions[0]+x),float(positions[-1]+x)))
   if len(endpoints)==2:pairs.append([endpoints[1][0]-endpoints[0][0],endpoints[1][1]-endpoints[0][1]])
  if len(pairs)>=20:
   p=np.array(pairs);results.append(dict(threshold=threshold,rows=len(pairs),left_edge_median_delta_px=float(np.median(p[:,0])),right_edge_median_delta_px=float(np.median(p[:,1]))))
 return results


def main():
 raw=(SITE/'live-capture-data.js').read_text().split('=',1)[1].strip().rstrip(';')
 captures=json.loads(raw);OUTPUT.mkdir(parents=True,exist_ok=True);data=[]
 sheet=Image.new('RGB',(1350,len(captures)*370),'#171b22');draw=ImageDraw.Draw(sheet)
 for i,item in enumerate(captures):
  pid=item['capture']['pose_id'];source=ROOT/'outputs/replug_camera_live'/item['run_id']/pid
  output=OUTPUT/item['run_id']/pid;output.mkdir(parents=True,exist_ok=True)
  entry=dict(pose_id=pid,run_id=item['run_id'],episode=item['capture']['episode_index'],frame=item['capture']['frame_index'],views={})
  for view,regions in REGIONS.items():
   a=cv2.imread(str(source/f'{view}_reference.png'));b=cv2.imread(str(source/f'{view}.png'))
   try:
    registered,fit,matches=register_mount(a,b,regions['mount'])
    fit['available']=True
    fit['silhouette_checks']=silhouette_check(a,registered,regions['body'])
   except ValueError as exc:
    registered=b.copy();matches=None
    fit=dict(available=False,reason=str(exc),inliers=0,unique_reference_features=0,mount_fit_median_residual_px=None,confidence='unavailable',silhouette_checks=[])
   prefix=f'{pid}_{view}'
   for region,box in regions.items():
    x,y,r,d=box
    for name,im in [('reference',a),('live',b),('aligned',registered),('overlay',cv2.addWeighted(a,.5,registered,.5,0))]:
     if not fit['available'] and name in ('aligned','overlay'):continue
     cv2.imwrite(str(output/f'{prefix}_{region}_{name}.png'),im[y:d,x:r])
   x,y,r,d=regions['body'];edges=cv2.addWeighted(a[y:d,x:r],.5,registered[y:d,x:r],.5,0)
   for im,color in [(a,(255,220,40)),(registered,(220,60,255))]:
    mask=(cv2.cvtColor(im[y:d,x:r],cv2.COLOR_BGR2GRAY)<65).astype(np.uint8)*255
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    canvas=np.zeros_like(edges)
    cv2.drawContours(canvas,[c for c in contours if cv2.contourArea(c)>500],-1,color,1,cv2.LINE_AA)
    canvas[:3]=0;canvas[-3:]=0;canvas[:,:3]=0;canvas[:,-3:]=0
    valid=canvas.max(axis=2)>0;edges[valid]=canvas[valid]
   cv2.imwrite(str(output/f'{prefix}_body_contours.png'),edges) if fit['available'] else None
   context=a.copy()
   for region,color in [('mount',(80,220,100)),('body',(220,180,50))]:
    x,y,r,d=regions[region];cv2.rectangle(context,(x,y),(r,d),color,2)
    cv2.putText(context,region,(x+3,y+18),cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
   x,y,r,d=regions['context'];cv2.imwrite(str(output/f'{prefix}_regions.png'),context[y:d,x:r])
   if matches is not None:cv2.imwrite(str(output/f'{prefix}_matches.jpg'),matches)
   (output/f'{prefix}_measurements.json').write_text(json.dumps(fit,indent=2)+'\n')
   report_dest=SITE/'assets/capture-archive/mount_hypothesis'/item['run_id']/pid
   report_dest.mkdir(parents=True,exist_ok=True)
   (report_dest/f'{prefix}_measurements.json').write_text(json.dumps(fit,indent=2)+'\n')
   entry['views'][view]=dict(prefix=str(report_dest.relative_to(SITE)/prefix),fit=fit)
   print(pid,view,{k:fit[k] for k in ['inliers','unique_reference_features','mount_fit_median_residual_px','confidence','silhouette_checks']})
   if view=='static_left':
    for j,(name,label) in enumerate([('reference','Reference'),('aligned','Live: mount aligned'),('overlay','50/50 overlay: mount aligned')]):
     im=Image.open(output/f'{prefix}_context_{name if fit['available'] or name=='reference' else 'live'}.png');sheet.paste(im,(450*j,370*i+20));draw.text((450*j+5,370*i+3),pid+' '+(label if fit['available'] else 'Registration unavailable'),fill='white')
  data.append(entry)
 sheet.save(OUTPUT/'mount_aligned_comparison.jpg')
 (SITE/'mount-check-data.js').write_text('window.MOUNT_CHECK = '+json.dumps(data)+';\n')
 publish_visual_assets()


if __name__=='__main__':main()
