"""Constraints for turning a carton. +X is forward, +Y left, +Z up."""
from dataclasses import dataclass
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from build import AJ, HALF
from .core import RuleSet, require
from .clearance import audit_clearances


def transport(x, tolerance):
    # A comparison of only start and finish would miss an outward excursion.
    excursion = x-np.minimum.accumulate(x)
    i = int(excursion.argmax())
    require(excursion[i] <= tolerance, f"outward motion {excursion[i]*1000:.5f} mm at step {i}")
    return 1000*excursion[i]


MAX_OVERHANG_M = .100
TABLE_RESERVE_M = .002


def deck_bounds(m):
    deck = m.geom("table_surface")
    rotation = Rotation.from_quat(np.roll(deck.quat,-1)).as_matrix()
    return deck.pos[:2].copy(), (abs(rotation) @ deck.size)[:2]


def deck_margins(qpos, center, half):
    # All four edges, including the union of roller and transfer surfaces.
    rotation = Rotation.from_quat(np.roll(qpos[:,-4:],-1,axis=1)).as_matrix()
    extent = abs(rotation[:,:2]) @ HALF
    delta = qpos[:,-7:-5]-center
    return np.c_[half+delta-extent, half-delta-extent]


class DeckGuard:
    """Stop a rollout before a projected corner crosses the deck perimeter."""
    def __init__(self, m):
        self.center, self.half = deck_bounds(m)
        self.rotation = np.empty(9)

    def check(self, q, i):
        mj.mju_quat2Mat(self.rotation, q[-4:])
        extent = abs(self.rotation[:6].reshape(2,3)) @ HALF
        margin = min(self.half - abs(q[-7:-5]-self.center) - extent)
        if not margin >= TABLE_RESERVE_M:
            raise ValueError(f"deck reserve {1000*margin:.3f} mm at step {i}")


def footprint(qpos, center, half, limit=MAX_OVERHANG_M):
    margins = deck_margins(qpos, center, half)
    limit = min(MAX_OVERHANG_M, limit)
    i, face = np.unravel_index(margins.argmin(), margins.shape)
    require(margins[i,face] > -limit+1e-12,
            f"carton overhang {-margins[i,face]*1000:.2f} mm at step {i}")
    return dict(max_overhang_mm=max(0., -1000*margins.min()),
                minimum_margin_mm=1000*margins.min(), step=int(i),
                nearest_edge=("-X","-Y","+X","+Y")[face],
                final_near_margin_mm=1000*margins[-1,0])


@dataclass(frozen=True)
class TurnBox:
    initial_flip_deg: tuple = (168., 172.)
    return_flip_deg: tuple = (178., 182.)
    overhang_limit_m: float = MAX_OVERHANG_M
    rebound_tolerance_m: float = .00005
    parked_above_m: float = .10
    angle_tolerance_deg: float = .5
    min_peel_deg: float = 20.
    side_cos_min: float = .995

    target_yaw_deg = 90.  # recorded yaw uses the infeed as zero

    def rules(self, *extra):
        return RuleSet("turn_box", (self.wrists, self.contacts, self.release,
                                    self.carton, self.clearances, *extra))

    def wrists(self, episode):
        a, e, m = episode.data, episode.events, episode.model
        home = m.key_ctrl[0]
        state, cmd = a["qpos"][:,AJ], a["ctrl"]
        require(np.allclose(state[0],home,atol=1e-9,rtol=0) and
                np.allclose(cmd[0],home,atol=1e-9,rtol=0), "episode must start at Home")
        require(np.allclose(state[-1],home,atol=1e-5,rtol=0), "failed to return Home")
        lo, hi = m.jnt_range[AJ].T
        for positions in (cmd,state):
            require(np.all((lo <= positions) & (positions <= hi)), "joint limit")
        require(0 < e["turn_end_i"] < e["approach_i"] < e["pull_i"] < e.get("handoff_i",e["lock_i"]) <
                e["off_i"] < e["peel_end_i"] < e["ready_i"] < e["reorient_i"] <
                e["flip_back_end_i"] < e["push_i"] < e["center_i"] <
                e["return_start_i"] < e["return_i"] < len(cmd), "invalid stage order")

        def single(start, stop, sign, limits):
            other = np.arange(14) != 11
            moved = cmd[start:stop+1,other]-home[other]
            require(abs(moved).max() < 1e-9, "non-J5 command during flip")
            drift = np.degrees(abs(state[start:stop+1,other]-home[other]).max())
            require(drift < .01, f"other axes moved {drift} deg during flip")
            for x in (cmd,state):
                wrist = sign*np.degrees(x[start:stop+1,11]-x[start,11])
                require(limits[0]-.01 <= wrist[-1] <= limits[1]+.01, "J5 angle outside range")
                require((np.maximum.accumulate(wrist)-wrist).max() < .02, "J5 reversed during flip")
            return dict(signed_deg=sign*wrist[-1], other_axes_max_deg=drift)
        first = single(0,e["approach_i"],-1,self.initial_flip_deg)
        back = single(e["reorient_i"],e["push_i"]-1,1,self.return_flip_deg)
        require(abs(state[e["push_i"]-1,11]-home[11]) < np.deg2rad(.01), "J5 not home")
        return dict(initial=first, reverse=back)

    def contacts(self, episode):
        a,e = episode.data, episode.events
        require(not a["unexpected"], f"unexpected contact {a['unexpected']}")
        active = a["touch"] | a["sealed"].any(axis=2) | (a["hit"] > 0)
        require(not active.all(axis=1).any(), "both hands touching carton")
        require(a["side_cos"].min() >= self.side_cos_min and a["edge_clearance"].min()>0,
                "contact with lid, bottom or horizontal edge")
        require(a["seal_side"].all(), "seal outside a side face")
        require(not active[:e["approach_i"]].any() and
                not active[e["peel_end_i"]:e["push_i"]].any(), "contact during free motion")
        require(active[e["push_i"]:].any(), "no side correction")
        require(not a["valves"][e["push_i"]:].any(), "powered side correction")
        # Conservative top of the actual oriented box.
        mat = Rotation.from_quat(np.roll(a["qpos"][:,-4:],-1,axis=1)).as_matrix()
        top = a["qpos"][:,-5] + abs(mat[:,2]) @ HALF
        height = (a["tool_bottom"][:,::-1]-top[:,None])[active].min()
        require(height >= self.parked_above_m, "idle hand not raised")
        return dict(idle_cup_clearance_mm=height*1000, active_steps_L_R=active.sum(0).tolist(),
                    simultaneous_steps=int(active.all(1).sum()), side_cos_min=a["side_cos"].min(),
                    min_top_or_bottom_margin_mm=1000*a["edge_clearance"].min(),
                    side_correction_steps=int(active[e["push_i"]:].any(1).sum()))

    def release(self, episode):
        a,e = episode.data, episode.events
        off, end = e["off_i"], e["peel_end_i"]
        valve = a["valves"]
        seal = a["sealed"][:,1]
        n = seal.sum(axis=1)
        require(not valve[:,0].any() and not valve[off:].any() and valve[off-1,1] and
                np.count_nonzero(np.diff(valve[:,1])) == 2, "expected one right valve pulse")
        require(not a["sealed"][:,0].any() and np.all(n[e["pull_i"]:off+1]>0),
                "lost side grip or instantaneous vent")
        require(np.all(np.diff(n[off:]) <= 0) and np.all(a["vac_force"] >= 0),
                "re-seal or reverse pressure")
        lost = np.flatnonzero(n)[-1]+1
        require(off < lost < end and a["touch"][lost:end,1].any(),
                "missing residual suction or passive contact")
        normal = a["right_normal"][off:end+1]
        angle = np.unwrap(np.arctan2(normal[:,2],normal[:,0]))
        peel = np.rad2deg(angle-angle[0])
        require(peel[-1] >= self.min_peel_deg and peel[lost-off] > 2. and
                (np.maximum.accumulate(peel)-peel).max() < .1,
                "right wrist must peel counterclockwise while loaded")
        # Reject a straight withdrawal followed by rotation in free space.
        displacement = a["pads"][off:end+1,1]-a["pads"][off,1]
        retreat = -displacement @ normal[0]
        require(peel[retreat >= .005].size and peel[retreat >= .005].min() > 1.,
                "straight withdrawal before peel")
        rows = []
        for row in (slice(0,5),slice(5,9),slice(9,14)):
            ticks = np.flatnonzero(seal[:,row].any(1))
            if ticks.size:
                rows.append(round((int(ticks[-1])+1-off)*episode.dt*1000,3))
        require(len(set(rows)) >= 2, "cups did not peel progressively")
        delta = a["qpos"][off:end+1,-7:-5]-a["qpos"][off,-7:-5]
        shift = np.linalg.norm(delta,axis=1).max()
        require(shift < .003, "box dragged during peel")
        return dict(row_release_ms=rows, peel_deg=peel[-1], at_unseal_deg=peel[lost-off],
                    passive_after_vent_ms=1000*episode.dt*a["touch"][lost:end,1].sum(),
                    box_shift_mm=shift*1000, compression_at_unseal_mm=1000*a["compression"][lost,1].max())

    def travel(self, a, e):
        return dict(max_outward_mm=transport(a["qpos"][:,-7],self.rebound_tolerance_m))

    def final_pose(self, episode):
        yaw = (episode.data["yaw"][-1]-self.target_yaw_deg+90) % 180-90
        require(abs(yaw)<self.angle_tolerance_deg, f"final yaw {yaw:.3f} deg")
        return dict(final_yaw_deg=yaw)

    def carton(self, episode):
        a,e,m = episode.data, episode.events, episode.model
        q = a["qpos"]
        x = q[:,-7]
        travel = self.travel(a, e)
        require(x[-1] < x[e["push_i"]] < x[0], "both drag and side stroke must bring box closer")
        require(abs(q[e["off_i"],-6]-.47) < .13, "not near centre before release")
        bounds = footprint(q,*deck_bounds(m),self.overhang_limit_m)
        final = self.final_pose(episode)
        require(a["tilt"].max() < .5 and a["supported"][-1], "carton tilted or unsupported")
        require(np.max(abs(q[-round(1/episode.dt):,-7:]-q[-1,-7:])) < .0001, "unstable finish")
        return dict(**bounds, approach_mm=1000*(x[0]-x[-1]), **travel,
                    side_approach_mm=1000*(x[e["push_i"]]-x[-1]), **final)

    def clearances(self, episode):
        return audit_clearances(episode.model, episode.data["qpos"], episode.dt)
