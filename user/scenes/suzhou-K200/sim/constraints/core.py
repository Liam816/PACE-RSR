"""Contact measurements for the dual-arm task and shared episode checks."""
import numpy as np

from foundation.validation import Episode, RuleSet, Violation, require


class ContactLog:
    """One row per physics tick, including unpowered touches and residual seals.

    Contact frames and seal anchors are evaluated in the actual carton frame.
    Called after mj_step, whose contacts and geometry refer to the pre-step qpos.
    """
    def __init__(self, model, n):
        self.data = {
            "touch": np.zeros((n, 2), bool),
            "side_cos": np.ones(n),
            "edge_clearance": np.full(n, float(model.geom("carton_collision").size[2])),
            "seal_side": np.ones(n, bool),
            "tool_bottom": np.empty((n, 2)),
            "right_normal": np.empty((n, 3)),
        }
        self.tools = [model.body("suction_"+s).id for s in "LR"]
        self.cups = np.array([[model.geom(f"cup_{s}_{j:02d}").id for j in range(14)]
                              for s in "LR"])
        self.radii = model.geom_rbound[self.cups]

    def __call__(self, i, engine):
        d = engine.d
        log = self.data
        log["right_normal"][i] = d.xmat[self.tools[1]].reshape(3,3)[:,0]
        # Conservative lower bound on all cup shapes, including deformed lips.
        log["tool_bottom"][i] = (d.geom_xpos[self.cups, 2]-self.radii).min(axis=1)
        carton = d.xmat[engine.box].reshape(3,3)
        for contact in d.contact:
            g,h = contact.geom
            if g == engine.cart:
                h,g = g,h
            if h != engine.cart or g not in engine.cups:
                continue
            log["touch"][i, engine.cups[g]//14] = True
            n = contact.frame[:3] @ carton
            # An outer cup can graze a vertical edge between two side panels.
            # Its normal is still horizontal. Test height independently as well.
            log["side_cos"][i] = min(log["side_cos"][i], np.hypot(n[0], n[1]))
            z = (contact.pos-d.xpos[engine.box]) @ carton[:,2]
            log["edge_clearance"][i] = min(log["edge_clearance"][i], engine.half[2]-abs(z))
        if engine.attached:
            anchors = engine.m.eq_data[engine.sealed.ravel(),3:6] / engine.half
            log["seal_side"][i] = np.all(np.argmax(abs(anchors),axis=1) != 2)
