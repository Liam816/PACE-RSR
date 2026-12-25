"""Right-arm entry clearance, including proxies whose contacts are disabled."""
import mujoco as mj
import numpy as np

from constraints.core import require


DESCENT_M = .100


class ApproachGuard:
    """Guard the four seconds from Home to the pre-contact position.

    Use fresh kinematics on an isolated state. Immediately after mj_step the
    simulation geometry may still correspond to the previous physics tick.
    """
    def __init__(self, model, start_i, hand="R"):
        self.model = model
        self.data = mj.MjData(model)
        dt = float(model.opt.timestep)
        self.start = int(start_i)
        self.level = self.start + round(3./dt)
        self.end = self.start + round(4./dt)
        self.box = model.geom('carton_collision').id
        self.pad = model.site('pad_'+hand).id
        groups = dict(cups=[f'cup_R_{j:02d}' for j in range(14)],
                      tool=['shell_R_mount','shell_R_rail','shell_R_elbow','spacer_R'],
                      links=[f'hull_Link{j}_R' for j in range(1,8)])
        self.names = tuple(groups)
        self.ids = [(model.geom(g.replace('_R','_'+hand)).id,j) for j,name in enumerate(groups) for g in groups[name]]
        self.dist = [[10.]*3 for _ in range(2)]
        self.ticks = [[self.start]*3 for _ in range(2)]
        self.low = float('inf')
        self.lift = 0.

    def check(self, qpos, i, *, enforce=True):
        if not self.start <= i <= self.end:
            return
        if not np.isfinite(qpos).all():
            raise ValueError(f'Invalid right-arm approach pose at step {i}')
        d = self.data
        d.qpos[:] = qpos
        mj.mj_fwdKinematics(self.model,d)
        z = float(d.site_xpos[self.pad,2])
        self.low = min(self.low,z)
        self.lift = max(self.lift,z-self.low)
        phase = int(i > self.level)
        best = self.dist[phase]
        for g,j in self.ids:
            # The running minimum lets MuJoCo prune more distant pairs.
            gap = mj.mj_geomDistance(self.model,d,g,self.box,best[j],None)
            if gap < best[j]:
                best[j] = gap
                self.ticks[phase][j] = i
        if enforce:
            if phase == 0:
                require(min(best) >= DESCENT_M,
                        f'right sweep/descent clearance {1000*min(best):.2f} mm at step {i}')
            else:
                require(min(best) > 0., f'premature right side contact at step {i}')

    def report(self):
        ok = min(self.dist[0]) >= DESCENT_M and min(self.dist[1]) > 0.
        return dict(start_i=self.start, level_i=self.level, end_i=self.end, passed=ok,
                    required_clearance_mm=1000*DESCENT_M,
                    descent_mm=dict(zip(self.names,np.asarray(self.dist[0])*1000)),
                    descent_min_i=dict(zip(self.names,self.ticks[0])),
                    insertion_mm=dict(zip(self.names,np.asarray(self.dist[1])*1000)),
                    insertion_min_i=dict(zip(self.names,self.ticks[1])),
                    max_upward_reversal_mm=1000*self.lift)


def check_approach(m, qpos, start_i, *, enforce=True, hand="R"):
    """Audit the executed sweep, descent and level insertion from the archive."""
    guard = ApproachGuard(m,start_i,hand)
    q = np.asarray(qpos)
    if q.ndim != 2 or q.shape[1] != m.nq or guard.start < 0 or guard.end >= len(q):
        raise ValueError('Missing poses for four-second right-hand approach')
    for i in range(guard.start,guard.end+1):
        guard.check(q[i],i,enforce=enforce)
    return guard.report()
