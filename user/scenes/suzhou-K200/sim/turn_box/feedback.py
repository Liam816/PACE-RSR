"""Passive contact servo. Camera measurements and joint commands use separate clocks."""
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from build import TABLE
from capture23.registration import sensor, MODELS
from motion import IK, smooth
from preferences import final_alignment
from . import vision

PERIOD = 100  # 10 Hz policy; integration remains at 1 kHz
PHASES = ('idle', 'observe', 'probe', 'advance', 'trim', 'release', 'settle', 'reverse', 'lost')


def wrap(a):
    return (a+180.)%360.-180.


class TopTracker:
    """Synthetic subpixel top features with frustum and robot occlusion tests.

    The simulator supplies labelled image coordinates, not an RGB detector.
    Only the pixel measurements and known top plane enter the pose fit.
    """
    def __init__(self, m):
        self.m, self.view = m, mj.MjData(m)
        self.eye, self.axes = sensor('head')
        self.T = np.eye(4)
        self.T[:3, :3], self.T[:3, 3] = self.axes, self.eye
        self.half = m.geom('carton_collision').size.copy()
        self.xy = np.array([(x,y) for x in (-1,0,1) for y in (-1,0,1)
                            if x or y]) * (self.half[:2]-.014)
        self.local = np.c_[self.xy, np.full(len(self.xy), self.half[2])]
        self.group = np.array([0,1,0,0,0,0], 'B')
        self.box = m.body('carton').id
        self.hit = np.zeros(1, 'i')

    def pixels(self, q):
        d = self.view
        d.qpos[:] = q
        mj.mj_fwdKinematics(self.m, d)
        world = vision.world(d, self.local)
        uv = vision.project(self.T, world)
        valid = ((uv >= 0) & (uv < [640,480])).all(1)
        for j in np.flatnonzero(valid):
            ray = world[j]-self.eye
            length = np.linalg.norm(ray)
            ray /= length
            dist = mj.mj_ray(self.m, d, self.eye+.055*ray, ray, self.group, True,
                             self.box, self.hit)
            valid[j] = dist < 0 or dist+.055 >= length-.001
        return np.rint(uv[valid]*4)/4, self.xy[valid]

    def fit(self, uv, local):
        if len(uv) < 3:
            return None
        k = MODELS['head']
        norm = (uv-[k['cx'], k['cy']])/[k['fx'], k['fy']]
        # Invert the same projection as the simulator, including distortion.
        xy = norm.copy()
        for _ in range(5):
            xyz = np.c_[xy, np.ones(len(uv))] @ self.axes.T + self.eye
            xy += (uv-vision.project(self.T, xyz))/[k['fx'], k['fy']]
        rays = np.c_[xy, np.ones(len(uv))] @ self.axes.T
        top = TABLE + 2*self.half[2]
        points = self.eye[:2] + rays[:, :2]*((top-self.eye[2])/rays[:,2,None])
        u,v = local-local.mean(0), points-points.mean(0)
        theta = np.arctan2(u[:,0]@v[:,1]-u[:,1]@v[:,0], (u*v).sum())
        c,s = np.cos(theta),np.sin(theta)
        centers = points-local@[[c,s],[-s,c]]
        if np.max(np.linalg.norm(centers-centers.mean(0), axis=1)) > .002:
            return None
        return np.r_[centers.mean(0), np.degrees(theta)]

    def observe(self, q):
        return self.fit(*self.pixels(q))


def contact(engine, hand):
    return any(engine.cart in pair and any(engine.cups.get(g,-14)//14 == hand for g in pair)
               for pair in engine.d.contact.geom)


def satisfied(dy, da, speed, omega, alignment=None):
    return ((alignment or final_alignment()).accepts(dy, da)
            and abs(speed)<.0025 and abs(omega)<.6)


def decision(touched, probing, speed, omega, remaining, da, final):
    if not touched:
        return 'observe', .82 if probing else .65
    if probing:
        return 'probe', .36
    if final and abs(remaining)<.032 and abs(da)<4:
        return 'trim', .52
    # Heavy/sliding cartons respond differently to the same joint command.
    rate = 1.08 - .45*max(abs(speed)/.105, abs(omega)/18.)
    return 'advance', float(np.clip(rate, .45, 1.05))


def lengthen(remaining, yaw):
    """Bound same-contact corrections to a few mm and a small wrist rotation."""
    return np.array([np.clip(remaining*.78, -.002, .004),
                     np.clip(-yaw*1.15, -1.35, 1.35)])


class Servo:
    def __init__(self, engine, events, guard, *, center_y=None):
        self.engine, self.events, self.guard = engine, events, guard
        self.tracker = TopTracker(engine.m)
        self.alignment = final_alignment(events)
        self.center_y = center_y
        self.trace = events.setdefault('feedback', [])
        self.segments = events.setdefault('strokes', [])

    def observe(self):
        p = self.tracker.observe(self.engine.d.qpos)
        if p is None:
            raise ValueError(f'Insufficient visible head features at {self.engine.i}')
        return p

    def errors(self, pose, goal):
        x,y,a = pose
        target = self.center_y(x,a) if self.center_y else goal[0]
        return target-y, wrap(a-goal[1])

    def drive(self, reference, stage, hand, *, goal=None, back=None):
        """Consume a kinematic reference at a rate recomputed from each observation.

        The next block only is committed. No trial integration, copying future
        states, or writes to the box pose. Blend small Cartesian corrections
        into the reference with a smooth joint offset including the release.
        """
        e = self.engine
        start = e.i
        if len(e.cmd)!=start:
            raise ValueError('Unconsumed controls')
        final = goal is not None
        sign = 2*hand-1
        hand_name = 'LR'[hand]
        ik = IK(e.m, hand_name)
        side = slice(7*hand,7*hand+7)
        bound = start+len(reference)+14000
        e.cmd = np.vstack([e.cmd,np.empty((bound-start,14))])
        def execute(block):
            end = e.i+len(block)
            if end>bound:
                raise ValueError(f'{stage}: feedback time budget')
            e.cmd[e.i:end] = block
            while e.i<end:
                e.step((False,False))
                if self.guard and e.i%10==0:
                    self.guard(e, self.events)

        def log(mode, pose, touched, rate=0., bias=None):
            row = dict(tick=e.i, stage=stage, hand=hand_name, mode=mode,
                       pose=pose.tolist() if pose is not None else None,
                       contact=bool(touched), rate=float(rate))
            if final and pose is not None:
                dy, da = self.errors(pose, goal)
                row.update(dy_mm=float(1000*dy), yaw_deg=float(da),
                           within_tolerance=self.alignment.accepts(dy, da))
            if bias is not None:
                row.update(feed_mm=float(1000*bias[0]), wrist_deg=float(bias[1]))
            self.trace.append(row)

        last = self.observe()
        if stage != 'recovery_i':
            log('observe',last,False)
        # Preserve the audited 4 s clearance manoeuvre. Probe before loading.
        execute(reference[:4000])
        cursor = 4000.
        stop = back-1200 if final else len(reference)-1
        first = None
        missing = stalled = 0
        previous = 1.
        joint_shift = np.zeros(7)
        offset = np.zeros(2)
        distance = 0.
        while cursor < stop:
            now = self.tracker.observe(e.d.qpos)
            touched = contact(e,hand)
            if now is None:
                missing += 1
                log('lost',None,touched)
                if missing>3:
                    raise ValueError(f'{stage}: lost track')
                execute(np.tile(e.cmd[e.i-1], (PERIOD,1)))
                continue
            if touched and first is None:
                first=e.i
            elapsed = PERIOD*(1+missing)/1000
            missing = 0
            speed = (now[1]-last[1])/elapsed
            omega = wrap(now[2]-last[2])/elapsed
            distance += np.linalg.norm(now[:2]-last[:2])
            last = now
            dy, da = self.errors(now,goal) if final else (0.,0.)
            aligned = final and self.alignment.accepts(dy,da)
            probing = first is None or e.i-first<350
            mode, rate = decision(touched, probing, speed, omega, dy, da, final)
            if first is not None and not touched and not final:
                mode, rate = 'release', 1.
            if distance>.65:
                raise ValueError(f'{stage}: excessive travel')
            if touched and not probing and abs(speed)<.0007 and abs(omega)<.18:
                stalled+=1
            else:
                stalled=0
            # Permit the nominal push to coast down. Once the observed carton
            # is at rest in the requested band, blend directly into withdrawal.
            if aligned and not probing and satisfied(dy,da,speed,omega,self.alignment):
                joint_shift = e.cmd[e.i-1,side] - reference[stop,side]
                break
            if stalled>12 and not aligned:
                raise ValueError(f'{stage}: no progress')
            # Compensate the observed remaining stroke and heading near the
            # brake. Bias ramps continuously, so there is no joint reset.
            rate = float(np.clip(rate, previous-.21, previous+.16))
            n = min(PERIOD, max(1,int(np.ceil((stop-cursor)/rate))))
            u = np.arange(1,n+1)/n
            progress = np.minimum(stop,cursor+np.cumsum(previous+(rate-previous)*smooth(u)))
            j = progress.astype(int)
            block = reference[j]+(reference[np.minimum(j+1,stop)]-reference[j])*(progress-j)[:,None]
            # Continue steering the loaded wrist during braking. Disabling
            # this while the carton is still sliding can cause outward drift.
            if final and touched and cursor >= stop-760:
                # Use the remaining robot motion, not the simulated load, to
                # predict release. Observe rotation as it decelerates.
                pad = ik.pose(reference[int(cursor),side])[0]
                finish = ik.pose(reference[stop,side])[0]
                left = finish[1]-pad[1]
                drift = np.clip(omega*abs(left)/max(abs(speed),.008), -2., 2.)
                offset += np.clip(lengthen(dy-left-sign*.0006, da+drift-.16)*[.27,.115], [-.00045,-.14],[.00045,.14])
                offset = np.clip(offset,[-.005,-1.6],[.005,1.6])
                mode = 'trim'
            if final and np.any(offset):
                q = block[-1,side].copy()
                p,r = ik.pose(q)
                axes = Rotation.from_euler('z', offset[1], degrees=True).as_matrix() @ r
                shift = ik.fit(q,(p+[sign*.003*offset[1],offset[0],0],axes))-q
                block[:,side] += joint_shift + smooth(u[:,None])*(shift-joint_shift)
                joint_shift = shift
            log(mode,now,touched,rate,offset if final else None)
            execute(block)
            cursor, previous = float(progress[-1]),rate
        if first is None:
            raise ValueError(f'{stage}: no contact')
        if final:
            # Observe under load before deciding whether to release. A
            # friction-limited undershoot can take another same-hand push.
            best = np.inf
            for attempt in range(4):
                before = self.observe()
                execute(np.tile(e.cmd[e.i-1],(180,1)))
                now = self.observe()
                dy,da = self.errors(now,goal)
                speed,omega = (now[1]-before[1])/.18, wrap(now[2]-before[2])/.18
                log('settle',now,contact(e,hand))
                score = abs(dy)*1000+abs(da-.15)*4
                if self.alignment.accepts(dy,da):
                    if satisfied(dy,da,speed,omega,self.alignment):
                        break
                    if attempt==3:
                        raise ValueError(f'{stage}: carton still moving')
                    continue
                if (attempt==3 or sign*dy < -.002
                        or score > best-.12):
                    break
                best = score
                bias = lengthen(sign*dy,da-.15)
                if abs(da)>.34:
                    bias[0] = max(.0007,bias[0])
                q = e.cmd[e.i-1,side].copy()
                p,r = ik.pose(q)
                target = ik.fit(q,(p+[sign*.003*bias[1],sign*bias[0],0],
                    Rotation.from_euler('z',bias[1],degrees=True).as_matrix()@r))
                block = np.tile(e.cmd[e.i-1], (350,1))
                block[:,side] += smooth(np.arange(1,351)[:,None]/350)*(target-q)
                log('trim',now,contact(e,hand),0.,bias)
                execute(block)
                joint_shift = target-reference[stop,side]
            center = e.i
            log('release', self.observe(),contact(e,hand))
            tail = reference[stop+1:].copy()
            tail[:1200,side] += (1-smooth(np.arange(1,1201)[:,None]/1200))*joint_shift
            self.confirmation = []
            execute(tail[:999])
            for j in range(999,1080,40):
                self.confirmation.append((e.i,e.d.qpos.copy()))
                execute(tail[j:j+40])
            execute(tail[1119:1200])
            ret = e.i-1
            log('observe',self.observe(),contact(e,hand))
            if contact(e,hand):
                raise ValueError('Hand not clear after retraction')
            execute(tail[1200:])
        e.cmd = e.cmd[:e.i].copy()
        self.segments.append(dict(stage=stage,start=start,end=e.i,hand=hand,first=first))
        if final:
            return dict(center_i=center, return_start_i=ret, lock_i=ret-120,
                        return_i=e.i-451)

    def finish_if_stable(self, goal):
        """Both hands are already clear. Confirm over time before skipping a stroke."""
        e = self.engine
        p = self.observe()
        if not self.alignment.accepts(*self.errors(p,goal)):
            return False
        start = e.i
        e.cmd = np.vstack((e.cmd, np.tile(e.m.key_ctrl[0], (850,1))))
        last_tick = -1
        for tick in range(850):
            e.step((False, False))
            if self.guard and e.i%10 == 0:
                self.guard(e, self.events)
            if tick in (149,299,449,849):
                q = self.observe()
                elapsed = (tick-last_tick)/1000
                if not satisfied(*self.errors(q,goal), (q[1]-p[1])/elapsed,
                                 wrap(q[2]-p[2])/elapsed, self.alignment):
                    raise ValueError('Lost alignment while checking stability')
                self.trace.append(dict(tick=e.i-1, stage='square_i', hand=None, mode='settle',
                                       pose=q.tolist(), contact=False, rate=0.))
                p, last_tick = q, tick
        self.events.update(center_i=start+150,lock_i=start+450,return_start_i=start+600,
                           return_i=start+700, termination='already_stable')
        return True

    def recover(self, target, half_y):
        """One bounded re-entry after release. Switch hands only for overshoot."""
        from . import arms, varied
        from .square import high_approach
        from motion import goal

        e = self.engine
        x,y,a = self.observe()
        dy, da = self.errors((x,y,a),target)
        if self.alignment.accepts(dy,da):
            self.events['termination'] = 'settled'
            return
        # The bounded correction budget applies to excess outside the band.
        if (abs(dy) > self.alignment.center_tolerance_m + .025 or
                abs(da) > self.alignment.yaw_tolerance_deg + 2.5):
            raise ValueError(f'Outside recovery envelope {dy:.4f} m, {da:.2f} deg')
        hand = int(dy>=0)
        side, sign = 'LR'[hand], 2*hand-1
        lever = min(1.302-x, np.clip(-sign*da*.065,-.065,.065))
        z = TABLE+min(.165,self.tracker.half[2]+.015)
        path = arms.Segment(e.m, side)
        def point(gap):
            # Shift the centre of pressure to counter an angular residual.
            return goal(x+lever,y-sign*(half_y+gap),90*sign+da,hand=side,
                        height=z,dip=-24*sign,invert=True)
        high_approach(path,point(.055),inward=.08,outward=.12*sign)
        path.arc(5.,lambda u:point(.055-.055*u),32)
        depth = .004 + min(abs(dy), .025)
        path.arc(6.4,lambda u:point(-depth*u),44)
        path.arc(7.6,lambda u:point(-depth*(1-u)+.08*u),30)
        path.joint(9.86,np.radians([-17,-54,10,-68,91,9,-20] if hand else
                                   [20,-43,-12,-84,-89,7,29]))
        path.home(12.1)
        self.events['recovery_i'] = e.i
        self.trace.append(dict(tick=e.i,stage='recovery_i',hand=side,mode='reverse' if not hand
                               else 'trim',pose=[float(x),float(y),float(a)],contact=False,
                               dy_mm=float(1000*dy),yaw_deg=float(da),rate=0.))
        self.events.update(self.drive(varied.command(e.m,path),'recovery_i',hand,goal=target,back=7600))
        self.events['termination'] = 'recovered' if hand else 'reversed'


def columns(trace, ticks, home):
    """Preserve Marvin control_phase. Timestamp each additional decision causally."""
    ts = np.array([r['tick'] for r in trace], dtype=np.int64)
    if np.any(np.diff(ts)<0):
        raise ValueError('Feedback log is out of order')
    j = np.searchsorted(ts,ticks,side='right')-1
    active = (j>=0)&(ticks<home)
    phase = np.array([PHASES.index(r['mode']) for r in trace])
    hand = np.array([(None,'L','R').index(r['hand']) for r in trace])
    return {'observation.feedback_phase': np.where(active,phase[j],0),
            'observation.feedback_hand': np.where(active,hand[j],0)}


def validate(ev, touch):
    """Validate the observed intervals against independent 1 kHz contact data."""
    if ev.get('termination') not in ('already_stable','settled','recovered','reversed'):
        return False
    rows = ev.get('feedback', [])
    strokes = ev.get('strokes')
    if not rows or strokes is None or (not strokes and ev['termination'] != 'already_stable'):
        return False
    cursor = ev['push_i']
    for s in strokes:
        start, end, hand = s['start'], s['end'], s['hand']
        if not (cursor<=start==ev[s['stage']]<=s['first']<end<=len(touch)):
            return False
        if not any(r['stage'] == s['stage'] and r['hand'] == 'LR'[hand]
                   and r['tick'] == s['first'] and r['contact'] for r in rows):
            return False
        if (touch[cursor:start].any() or touch[start:end,1-hand].any()
                or not touch[start:end,hand].any()):
            return False
        cursor = end
    if touch[cursor:].any():
        return False
    return bool(all(0<=r['tick']<len(touch) and r['mode'] in PHASES for r in rows)
                and all(a['tick']<=b['tick'] for a,b in zip(rows,rows[1:])))
