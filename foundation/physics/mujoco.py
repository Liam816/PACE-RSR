"""Control and replay a compiled MuJoCo model without assuming a robot layout."""

from operator import index as tick_index

import mujoco as mj
import numpy as np


class MuJoCoEngine:
    """One mutable simulation, optionally backed by a sequence of controls.

    Commands are indexed by the tick before integration and kept by reference
    so a feedback controller can update future rows. For reactive control, pass
    one actuator vector to step() or write data.ctrl directly without a sequence.
    Subclasses can initialize state before the first forward solve, implement
    contact logic before calling super().step(), and project limits afterwards.
    """

    def __init__(self, model: mj.MjModel, commands=None):
        self.m = model
        if commands is not None:
            shape = np.shape(commands)
            if len(shape) != 2 or shape[0] == 0 or shape[1] != model.nu:
                raise ValueError(f"Expected nonempty controls of shape (steps, {model.nu})")
        self.cmd = commands
        self.reset()

    @property
    def model(self) -> mj.MjModel:
        return self.m

    @property
    def data(self) -> mj.MjData:
        return self.d

    @property
    def index(self) -> int:
        return self.i

    def reset(self):
        """Replace the dynamic state and compute contacts at the initial pose."""
        self.i = 0
        self.d = mj.MjData(self.m)
        if self.cmd is not None:
            self.d.ctrl[:] = self.cmd[0]
        self.initialize()
        mj.mj_forward(self.m, self.d)

    def initialize(self):
        """Set scene-specific initial conditions on creation and every reset."""

    def step(self, control=None):
        """Integrate one tick. Explicit control overrides the current row only."""
        if control is None and self.cmd is not None:
            control = self.cmd[self.i]
        if control is not None:
            if np.shape(control) != (self.m.nu,):
                raise ValueError(f"Expected {self.m.nu} actuator values")
            self.d.ctrl[:] = control
        mj.mj_step(self.m, self.d)
        self.i += 1
        self.after_step()

    def after_step(self):
        """Apply any scene-specific corrections before the next control tick."""

    def advance(self, index: int):
        """Seek to an absolute tick by stepping the current control sequence.

        Seeking backwards resets and replays. One-off controls and external
        state edits are not recorded, so use a sequence for reproducible seeks.
        """
        index = tick_index(index)
        if index < 0 or (self.cmd is not None and index > len(self.cmd)):
            raise ValueError(f"Tick {index} is outside the control horizon")
        if index < self.i:
            self.reset()
        while self.i < index:
            self.step()
