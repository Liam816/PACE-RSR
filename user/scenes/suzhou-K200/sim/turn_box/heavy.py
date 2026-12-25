"""Loaded-carton physics. The reference replay keeps its original parameters."""
import mujoco as mj
import numpy as np

import physics
from build import CJ, DEFORM, DT, HALF
from motion import VENT, smooth
from .parcel import MASS_KG
from . import dynamics, leak


MIN_SEALS = 12
AXIAL_K = 1600.        # N/m
AXIAL_D = 10.          # N s/m
SIDE_K = 1160.         # N/m
SIDE_D = 6.            # N s/m
CONTRACTION_N = AXIAL_K * .010
# Engineering assumptions for the loaded rollout, not measured vacuum ratings.
PRESSURE_PA = 45_000.
AREA_FACTOR = .65
FILL_TAU_S = .010
STATE = mj.mjtState.mjSTATE_INTEGRATION


def apply(root):
    """Set mass before MJCF inertia inference, and tune all 28 bellows."""
    root.find(".//geom[@name='carton_collision']").set("mass", str(MASS_KG))
    for joint in root.iter("joint"):
        name = joint.get("name", "")
        if name.startswith("spring_"):
            joint.set("stiffness", str(AXIAL_K))
            joint.set("damping", str(AXIAL_D))
        elif name.startswith(("shearY_", "shearZ_")):
            joint.set("stiffness", str(SIDE_K))
            joint.set("damping", str(SIDE_D))
    return root


class Engine(physics.Engine):
    """Require simultaneous full-rim contacts before carrying a supported carton.

    A connect is provisional until its tensile and shear loads are checked.
    If any lip fails, discard that solver step, release it, and integrate the
    same command again. Normal grips lock out a failed lip until venting. Recovery
    profiles require physical separation before reacquiring on the same pulse.
    """

    def __init__(self, m, commands, vacuum=True, half=HALF):
        if not DEFORM:
            raise ValueError("The loaded grasp requires individual deformable cups")
        self.profile = leak.read(m)
        super().__init__(m, commands, vacuum, half)
        self.dynamics = dynamics.describe(m)
        seal_mu, pressure, self.fill_s = ((.69, PRESSURE_PA, FILL_TAU_S)
            if self.packing is None else self.packing[3:])
        ids = np.array(sorted(self.cups, key=self.cups.get))
        self.capacity_N = np.pi * m.geom_size[ids, 0]**2 * pressure * AREA_FACTOR
        self.friction = np.minimum(seal_mu, m.geom_friction[ids, 0])
        self._state = np.empty(mj.mj_stateSize(m, STATE))

    def reset(self):
        super().reset()
        self.leak = leak.Leak(self.profile) if self.profile else None
        if self.leak:
            w,x,y,z = self.d.qpos[-4:]
            self.leak.initial_yaw = np.degrees(np.arctan2(2*(x*y+w*z),1-2*(y*y+z*z)))
        self._retry = False
        self._failed = np.zeros_like(self.sealed)
        self.breaks = []
        self.vented = []
        self.peak_tension_N = self.peak_shear_N = self.peak_utilization = 0.
        self.peak_powered_utilization = 0.

    def _sync(self):
        self.attached = bool(self.sealed.any())
        self.d.eq_active[:] = self.sealed.ravel()
        self.d.qfrc_applied[CJ] = np.where(self.sealed, self.d.qfrc_applied[CJ], 0.)

    def vacuum(self, valves):
        if self._retry:
            return
        powered = np.asarray(valves, dtype=bool)
        self._failed[powered & ~self.valves] = False
        super().vacuum(valves)
        self.sealed[self._failed] = False
        # Only powered acquisition / transport needs the 12-cup interlock.
        # On venting, the remaining rims peel off independently.
        interlock = powered & (self.sealed.sum(1) < MIN_SEALS)
        if self.leak and self.leak.origin is not None:
            interlock[1] = False
        self.sealed[interlock] = False
        if self.leak:
            self.leak.update(self)
            self.d.qfrc_applied[CJ] *= self.leak.scale.reshape(2,14)
        self.started[~self.sealed] = np.inf
        self.d.qfrc_applied[CJ] *= CONTRACTION_N / physics.VAC_FORCE
        self._sync()
        if self.attached:
            mj.mj_getState(self.m, self.d, self._state, STATE)

    def _loads(self):
        ids = np.flatnonzero(self.sealed)
        # In this model the per-lip connects are the only equalities. MuJoCo
        # places their three world-frame rows first, in active equality order.
        f = self.d.efc_force[:3*len(ids)].reshape(-1, 3)
        n = self.d.xmat[self.lips[ids], ::3]
        axial = np.einsum('ij,ij->i', f, n)
        shear = np.linalg.norm(f - axial[:, None]*n, axis=1)
        tension = np.maximum(axial, 0.)
        # The open vacuum line fills faster than the 160 ms bellows motion.
        fill = -np.expm1(-(self.i*DT - self.started.ravel()[ids]) / self.fill_s)
        vent = smooth((self.close_at[ids//14] - (self.i-1)*DT) / VENT)
        limit = self.capacity_N[ids] * fill * vent
        if self.leak:
            limit *= self.leak.scale[ids]
        usage = np.hypot(tension, shear/self.friction[ids]) / limit
        return ids, tension, shear, usage

    def step(self, valves=None):
        super().step(valves)
        while self.attached:
            ids, tension, shear, usage = self._loads()
            failed = usage > 1.
            if not failed.any():
                self.peak_tension_N = max(self.peak_tension_N, float(tension.max()))
                self.peak_shear_N = max(self.peak_shear_N, float(shear.max()))
                self.peak_utilization = max(self.peak_utilization, float(usage.max()))
                powered = usage[self.valves[ids//14]]
                if powered.size:
                    self.peak_powered_utilization = max(self.peak_powered_utilization,
                                                        float(powered.max()))
                break
            for k in np.flatnonzero(failed):
                hand, cup = divmod(int(ids[k]), 14)
                events = self.breaks if self.valves[hand] else self.vented
                events.append(dict(step=self.i-1, hand="LR"[hand], cup=cup,
                                   tension_N=float(tension[k]), shear_N=float(shear[k]),
                                   utilization=float(usage[k])))
            self._failed.flat[ids[failed]] = True
            self.sealed[self._failed] = False
            lost = self.valves & (self.sealed.sum(1) < MIN_SEALS) & self._failed.any(1)
            if self.leak and self.leak.origin is not None:
                lost[1] = False
            self._failed[lost] = True
            self.sealed[lost] = False
            mj.mj_setState(self.m, self.d, self._state, STATE)
            self._sync()
            self.i -= 1
            self._retry = True
            try:
                super().step(valves)
            finally:
                self._retry = False
