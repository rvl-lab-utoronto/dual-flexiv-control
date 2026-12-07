"""Publish manually traced, untransformed demo-0 placement targets."""
import json
from pathlib import Path
from PIL import Image, ImageDraw
from build_camera_capture_viewer import publish_visual_assets
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/replug_camera_live/placement_guide'
SITE=ROOT/'sites/replug-first-frames/dist'
VIEWS={
 'static_left': dict(roi=[730,175,230,285], strip=[ [799,237],[792,242],[786,253],[783,274],[784,300],[798,422],[802,428],[813,431],[862,431],[871,428],[877,413],[883,393],[879,371],[860,280] ], charger=[[811,205],[856,205],[862,211],[867,226],[858,289],[854,295],[802,295],[796,289],[800,236],[801,216],[805,208]], seam=[[797,389],[806,395],[870,397],[882,391]], sockets=[[818,320],[843,320],[833,337],[824,361],[849,362],[841,379]]),
 'static_right': dict(roi=[490,175,230,285], strip=[[626,240],[631,244],[636,256],[638,284],[632,420],[628,428],[615,431],[560,431],[554,427],[551,417],[550,392],[562,268]], charger=[[568,205],[615,205],[621,213],[625,232],[626,287],[622,295],[572,295],[569,291],[563,241],[564,219]], seam=[[550,392],[559,397],[622,398],[634,393]], sockets=[[582,320],[607,320],[594,337],[577,361],[603,362],[590,379]])
}
OUT.mkdir(parents=True,exist_ok=True)
for view,data in VIEWS.items():
 source=ROOT/f'outputs/replug_first_frame_audit/observation.images.{view}/episode_000000.png'
 im=Image.open(source).convert('RGB'); im.save(OUT/f'{view}_reference.png')
 draw=ImageDraw.Draw(im)
 for key,color,closed in [('strip','#59eedc',False),('charger','#ffbf69',True),('seam','#59eedc',False)]:
  pts=[tuple(p) for p in data[key]]
  draw.line(pts+([pts[0]] if closed else []),fill=color,width=2)
 im.save(OUT/f'{view}_outlined.png')
 data['reference']=f'assets/capture-archive/placement_guide/{view}_reference.png'
 data['outlined']=f'assets/capture-archive/placement_guide/{view}_outlined.png'
manifest=dict(episode=0,frame=0,resolution=[1280,720],method='Manual trace of visible rigid edges; occluded strip edge omitted. Original image coordinates, no registration or depth correction.',views=VIEWS)
(OUT/'placement.json').write_text(json.dumps(manifest,indent=2)+'\n')
(SITE/'placement-data.json').write_text(json.dumps(manifest)+'\n')
publish_visual_assets()
