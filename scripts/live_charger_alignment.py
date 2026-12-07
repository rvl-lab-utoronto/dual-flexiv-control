#!/usr/bin/env python3
"""Local, read-only three-camera alignment viewer. Never sends robot/camera commands.

Consumes the dashboard wrist/proprio shared-memory streams and the existing ZED
viewer output. Camera ownership stays with those producers. Bind localhost only.
"""
from __future__ import annotations
import argparse,json,signal,threading,time
from collections import OrderedDict
from functools import partial
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse,parse_qs
import cv2
import numpy as np
from dual_flexiv_control.streams.registry import RegistryEntry
from dual_flexiv_control.streams.stream import StreamReader

ROOT=Path(__file__).resolve().parents[1]
SITE=ROOT/'sites/replug-charger-alignment/dist'
ZED=ROOT/'sites/replug-first-frames/dist'
VIEWS=('wrist_right','static_left','static_right')

class Feed:
    def __init__(self,stop):
        self.stop=stop;self.lock=threading.Lock();self.status={'state':'starting','published_at':time.time(),'views':{}};self.frames=OrderedDict();self.seq=0
        self.target=np.asarray(json.loads((SITE/'reference.json').read_text())['target_q_rad']);self.readers={};self.run_id=None
    def close(self):
        for r in self.readers.values():r.close()
        self.readers={}
    def sample(self,name,session):
        if session['run_id']!=self.run_id:self.close();self.run_id=session['run_id']
        if name not in self.readers:
            e=RegistryEntry.from_json(json.loads((ROOT/'runtime'/self.run_id/'streams'/f'{name}.json').read_text()))
            self.readers[name]=StreamReader.attach(e)
        r=self.readers[name];v=r.latest()
        if not v.n:raise RuntimeError(name+' has no samples')
        return v.data[-1],max(0,(time.monotonic_ns()-int(v.t_ns[-1]))/1e9),r.entry.sample_shape,int(v.seq[-1])
    @staticmethod
    def jpeg(rgb):
        ok,encoded=cv2.imencode('.jpg',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,92])
        if not ok:raise RuntimeError('JPEG encoding failed')
        return encoded.tobytes()
    def tick(self):
        s=json.loads((ROOT/'runtime/session.json').read_text());fresh=time.time()-s['heartbeat_ts']<2
        q,qa,_,_=self.sample('right_q',s);dq,da,_,_=self.sample('right_dq',s);rs,sa,_,_=self.sample('right_status',s)
        delta=np.rad2deg(q-self.target);robot_fresh=fresh and max(qa,da,sa)<.5 and np.isfinite(q).all()
        robot=dict(fresh=bool(robot_fresh),q_age_s=qa,max_joint_error_deg=float(np.max(abs(delta))),rms_joint_error_deg=float(np.sqrt(np.mean(delta**2))),joint_errors_deg=delta.tolist(),max_joint_speed_deg_s=float(np.max(abs(np.rad2deg(dq)))),control_active=bool(rs[2]),operational=bool(rs[0]),estop=bool(rs[1]),session_state=s['state'])
        robot['pose_matches']=bool(robot_fresh and robot['max_joint_error_deg']<=.1 and robot['max_joint_speed_deg_s']<.5 and not robot['control_active'] and s['state']=='viewing')
        try:
            g,age,_,_=self.sample('right_gripper',s);robot['gripper']={'width_mm':float(g[0]*1000),'age_s':age,'fresh':age<1,'moving':bool(g[2])}
        except Exception:robot['gripper']={'fresh':False}
        views={};frames={}
        try:
            pixels,age,shape,source_seq=self.sample('cam_wrist_right_color',s)
            assert shape==(480,640,3)
            views['wrist_right']={'fresh':bool(fresh and age<.75),'age_s':age,'source_sequence':source_seq,'width':640,'height':480}
            if views['wrist_right']['fresh']:frames['wrist_right']=self.jpeg(pixels.reshape(shape))
        except Exception as e:views['wrist_right']={'fresh':False,'error':str(e)}
        try:
            z=json.loads((ZED/'assets/live-overlay/status.json').read_text());age=max(0,time.time()-z['published_at']);good=z['status']=='live' and age<1
            for cam in ('static_left','static_right'):views[cam]={'fresh':good,'age_s':age,'source_sequence':z['sequence'],'width':1280,'height':720}
            if good:
                p=(ZED/z['frame']).resolve();assert p.parent==(ZED/'assets/live-overlay').resolve()
                img=cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),cv2.IMREAD_COLOR);assert img.shape==(1440,1280,3)
                for cam,part in [('static_left',img[:720]),('static_right',img[720:])]:
                    ok,buf=cv2.imencode('.jpg',part,[cv2.IMWRITE_JPEG_QUALITY,92]);assert ok;frames[cam]=buf.tobytes()
        except Exception as e:
            for cam in ('static_left','static_right'):views[cam]={'fresh':False,'error':str(e)}
        self.seq+=1
        status=dict(state='live',sequence=self.seq,published_at=time.time(),robot=robot,views=views,commands_enabled=False)
        for cam in frames:views[cam]['url']=f'/api/frame/{cam}.jpg?seq={self.seq}'
        with self.lock:
            self.status=status;self.frames[self.seq]=frames
            while len(self.frames)>12:self.frames.popitem(last=False)
    def run(self):
        try:
            while not self.stop.is_set():
                start=time.monotonic()
                try:self.tick()
                except Exception as e:
                    self.close()
                    with self.lock:self.status={'state':'unavailable','published_at':time.time(),'error':str(e),'views':{},'commands_enabled':False}
                self.stop.wait(max(0,.2-(time.monotonic()-start)))
        finally:self.close()

class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*args,feed,**kwargs):self.feed=feed;super().__init__(*args,directory=str(SITE),**kwargs)
    def log_message(self,*args):pass
    def end_headers(self):
        self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');super().end_headers()
    def payload(self,data,mime,status=200):
        self.send_response(status);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(data)));self.end_headers()
        try:self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError):pass
    def do_GET(self):
        u=urlparse(self.path)
        if u.path=='/api/status':
            with self.feed.lock:data=json.dumps(self.feed.status,allow_nan=False).encode()
            return self.payload(data,'application/json')
        if u.path.startswith('/api/frame/'):
            cam=u.path.rsplit('/',1)[-1].removesuffix('.jpg')
            try:seq=int(parse_qs(u.query)['seq'][0])
            except (KeyError,ValueError,IndexError):return self.send_error(400)
            with self.feed.lock:data=self.feed.frames.get(seq,{}).get(cam)
            return self.payload(data,'image/jpeg') if data else self.send_error(410)
        return super().do_GET()

def main():
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8772);args=p.parse_args();stop=threading.Event();feed=Feed(stop)
    server=ThreadingHTTPServer(('127.0.0.1',args.port),partial(Handler,feed=feed));worker=threading.Thread(target=feed.run,daemon=True);worker.start()
    def halt(*_):stop.set();threading.Thread(target=server.shutdown,daemon=True).start()
    signal.signal(signal.SIGINT,halt);signal.signal(signal.SIGTERM,halt)
    print(f'Live charger alignment: http://127.0.0.1:{args.port}/ (read-only)',flush=True)
    try:server.serve_forever(poll_interval=.2)
    finally:stop.set();worker.join(timeout=3);server.server_close()
if __name__=='__main__':main()
