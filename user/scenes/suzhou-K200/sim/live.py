"""Loopback-only dual optical viewer. Each frame advances a live MuJoCo simulation."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs, quote
from collections import deque
from time import monotonic
import argparse, json, math, threading, webbrowser
import cv2
import mujoco as mj
import numpy as np
from physics import Engine,phase
from build import D, DT, CJ, SJ, DEFORM, SCENE, RESULTS
from motion import plan
from optics import Render

class Simulation:
    def __init__(self):
        self.m=m=mj.MjModel.from_xml_path(str(SCENE))
        commands=plan(m)
        self.engine=Engine(m,commands)
        self.view=mj.MjData(m)
        self.r=Render(m,samples=1,rays=1)
        self.start_xy=m.qpos0[-7:-5].copy()
        self.total=(len(commands)-1)*DT
        self.changed=threading.Condition()
        self.seq=0;self.jpg=None;self.stamp=''
        self.speed=1.;self.playing=True;self.t=0.
        self.last=None;self.periods=deque(maxlen=25)
    def tick(self):
        now=monotonic()
        if self.last is not None and self.playing:
            # Freeze an inactive viewer rather than skipping the rest of a run.
            delta=now-self.last
            if delta<=1.25:
                self.t=min(self.total,self.t+delta*self.speed)
            if self.t>=self.total:self.playing=False
        self.last=now
    def control(self,action,value):
        with self.changed:
            self.tick()
            if action=='reset':
                self.playing=False;self.t=0.;self.engine.reset()
            elif action=='pause':self.playing=False
            elif action=='play':
                if self.t>=self.total:self.t=0.
                self.playing=True
            elif action=='speed' and value in (.5,1.,1.5):self.speed=float(value)
            elif action=='seek' and isinstance(value,(float,int)) and math.isfinite(value):
                self.t=min(self.total,max(float(value),0.))
            else:raise ValueError('unknown control')
            if self.t>=self.total:self.playing=False
            self.last=None;self.jpg=None;self.periods.clear()
            self.changed.notify_all()
    def frame(self,last):
        with self.changed:
            if last==self.seq and self.jpg and not self.playing:
                self.changed.wait(timeout=.95)
                if last==self.seq and self.jpg and not self.playing:return None
            if self.jpg and (not self.playing or (last>=0 and last<self.seq)):
                return self.stamp,self.jpg
            self.tick()
            start=monotonic();e=self.engine
            e.advance(round(self.t/DT))
            # Separate rendering data avoids perturbing the contact solver warm start.
            q=self.view.qpos
            q[:]=e.d.qpos
            mj.mj_forward(self.m,self.view)
            images=[self.r.frame(self.view,n) for n in ['head','front_fisheye']]
            ok,jpeg=cv2.imencode('.jpg',cv2.cvtColor(np.hstack(images),cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY,92])
            if not ok:raise RuntimeError('JPEG encoding failed')
            self.seq+=1
            end=monotonic()
            if end-start>.27:self.last=end
            self.periods.append(end)
            rate=(len(self.periods)-1)/max(.001,self.periods[-1]-self.periods[0])
            angle=math.degrees(math.atan2(*self.view.body('carton').xmat[[3,0]]))+90
            t=e.i*DT
            meta=dict(seq=self.seq,t=t,duration=self.total,phase=phase(t),vacuum=e.attached,
                 deform=DEFORM,compression_mm=(q[CJ]*1000).max(axis=1).tolist() if DEFORM else [0.,0.],
                 lateral_mm=(np.linalg.norm(q[SJ],axis=-1)*1000).max(axis=1).tolist() if DEFORM else [0.,0.],
                 sealed_count=int(e.sealed.sum()),
                 travel_mm=float(np.linalg.norm(q[-7:-5]-self.start_xy)*1000),yaw_deg=angle,
                 playing=self.playing,speed=self.speed,fps=round(rate,1) if self.playing else 0.)
            self.jpg=jpeg.tobytes()
            self.stamp=quote(json.dumps(meta,ensure_ascii=False,separators=(',',':')),safe='')
            return self.stamp,self.jpg

class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def log_message(self,fmt,*a):pass
    def respond(self,status,body=b'',typ='text/plain',state=None):
        self.send_response(status)
        self.send_header('Content-Type',typ)
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Cross-Origin-Resource-Policy','same-origin')
        if state:self.send_header('X-State',state)
        self.end_headers()
        try:self.wfile.write(body)
        except (ConnectionResetError,BrokenPipeError):pass
    def local(self):
        return self.headers.get('Host') in (f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}')
    def do_GET(self):
        if not self.local():return self.respond(403)
        u=urlsplit(self.path)
        if u.path=='/':return self.respond(200,(D/'live.html').read_bytes(),'text/html; charset=utf-8')
        if u.path=='/replay' and (RESULTS/'index.html').is_file():
            return self.respond(200,(RESULTS/'index.html').read_bytes(),'text/html; charset=utf-8')
        if u.path=='/favicon.ico':return self.respond(204)
        if u.path!='/frame':return self.respond(404)
        try:last=int(parse_qs(u.query).get('last',['-1'])[0])
        except ValueError:return self.respond(400)
        out=self.server.sim.frame(last)
        if out is None:return self.respond(204)
        return self.respond(200,out[1],'image/jpeg',out[0])
    def do_POST(self):
        if not self.local() or self.headers.get('Origin','http://'+self.headers['Host'])!='http://'+self.headers['Host']:
            self.close_connection=True;return self.respond(403)
        if self.path!='/control' or self.headers.get_content_type()!='application/json':
            self.close_connection=True;return self.respond(400)
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=512:raise ValueError()
            payload=json.loads(self.rfile.read(n))
            if not isinstance(payload,dict):raise ValueError()
            self.server.sim.control(payload['action'],payload.get('value'))
        except (ValueError,TypeError,KeyError):
            self.close_connection=True;return self.respond(400)
        self.respond(204)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--port',type=int,default=43869 if DEFORM else 43868)
    ap.add_argument('--open',action='store_true')
    args=ap.parse_args()
    with ThreadingHTTPServer(('127.0.0.1',args.port),Handler) as server:
        server.sim=Simulation()
        url=f'http://127.0.0.1:{server.server_port}/'
        print('K200 · '+('弹性' if DEFORM else '刚体')+'    '+url+'    Ctrl+C 退出',flush=True)
        if args.open:webbrowser.open(url)
        try:server.serve_forever()
        except KeyboardInterrupt:pass
