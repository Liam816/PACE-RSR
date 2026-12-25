"""Independent checks for loss of grip and recovery inside one right valve pulse."""

import numpy as np

from constraints.core import Episode, require
from constraints.turn_box import TurnBox
from .heavy import MIN_SEALS


def _runs(mask, offset):
    """Half-open intervals in the 1 kHz contact log."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False])) + offset
    return edges.reshape(-1, 2).tolist()


def _yaw(q):
    w, x, y, z = q[:, -4:].T
    return np.degrees(np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))


def transport(a, ev):
    """Measure the pickup from archived states, independently of the policy's verdict.

    Seal and valve row i describe the transition from qpos[i] to qpos[i+1].
    The normal route still requires an uninterrupted 12-cup transport.
    """
    q, valves, sealed = a["qpos"], a["valves"], a["sealed"]
    on, pull, off, end = (ev[k] for k in ("on_i", "pull_i", "off_i", "peel_end_i"))
    require(0 < on <= pull - 160 < pull < off < end < len(q), "invalid transport window")
    require(
        valves.shape == (len(q), 2) and sealed.shape == (len(q), 2, 14), "invalid suction log shape"
    )
    n = sealed[:, 1].sum(axis=1, dtype=int)
    pulse = (
        not valves[:, 0].any()
        and not valves[:on, 1].any()
        and valves[on:off, 1].all()
        and not valves[off:].any()
        and not sealed[:, 0].any()
        and not n[:on].any()
    )
    vent = not n[end:].any() and not (sealed[off + 1 :, 1] & ~sealed[off:-1, 1]).any()
    yaw = _yaw(q[pull : off + 1])
    travel = float(q[off, -6] - q[pull, -6])
    angle = float(yaw[-1] - yaw[0])
    minimum = int(n[pull - 160 : off].min())
    result = dict(
        mode=None,
        held=bool(pulse and minimum >= MIN_SEALS),
        released=bool(pulse and vent and n[off] > 0),
        pull=travel > 0.4,
        turn=angle > 55.0,
        min_seals=minimum,
    )
    if "suction_recovery" not in ev:
        return result

    fault = ev["suction_recovery"]
    require(
        isinstance(fault, dict) and fault.get("mode") in ("partial", "regrip", "retry"),
        "unknown suction recovery mode",
    )
    mode = fault["mode"]
    detected = fault.get("detected_i")
    probes = fault.get("probes")
    require(
        type(detected) is int and pull < detected < off and isinstance(probes, list),
        "invalid suction recovery detection",
    )
    observations = fault.get("observations", [])
    require(isinstance(observations, list) and observations, "missing suction observations")
    ticks = [o["tick"] for o in observations]
    require(
        detected in ticks
        and all(type(t) is int and 0 <= t < len(q) for t in ticks)
        and all(t <= u for t, u in zip(ticks, ticks[1:])),
        "invalid observation clock",
    )
    for obs in observations:
        require(
            len(obs["pose"]) == len(obs["pad"]) == 3
            and np.isfinite([*obs["pose"], *obs["pad"], obs["yaw_deg"]]).all()
            and isinstance(obs["contact"], (bool, np.bool_)),
            "invalid suction observation",
        )
    losses = _runs(n[pull:off] < MIN_SEALS, pull)
    force = a["vac_force"]
    touch = a["touch"]
    # The contact and pad at an observation come from the most recent step.
    idx = np.asarray(ticks) - 1
    require(
        min(ticks) >= pull
        and max(ticks) <= off
        and np.array_equal(touch[idx, 1], [o["contact"] for o in observations])
        and np.allclose(a["pads"][idx, 1], [o["pad"] for o in observations], atol=1e-7, rtol=0),
        "suction observation does not match the physical trace",
    )
    loaded = np.all(n[pull - 160 : pull + 1] >= MIN_SEALS)
    # A vacuum command alone is insufficient. The carton must actually travel
    # with the right cups loaded before the first loss of seal.
    first = losses[0][0] if losses else pull
    carried = float(q[first, -6] - q[pull, -6])
    initial = (
        loaded
        and carried > 0.001
        and (force[pull:first, 1] > 0).any()
        and first <= detected
        and pulse
        and not touch[on:off, 0].any()
    )
    result.update(
        mode=mode,
        held=False,
        pull=travel > 0.35,
        detected_i=detected,
        loss_windows=losses,
        initial_travel_mm=round(1000 * carried, 6),
        travel_mm=round(1000 * travel, 6),
        powered_deg=round(angle, 6),
    )
    if mode == "partial":
        target = fault.get("target_yaw_deg")
        require(type(target) in (int, float) and np.isfinite(target), "missing handover heading")
        # The -X panel faces the right cups. Project both normals horizontally
        # so the wrist's deliberate vertical dip cannot qualify as yaw slip.
        nx, ny = a["right_normal"][first:off, :2].T
        heading = np.degrees(np.arctan2(ny, nx))
        slip = abs((heading - yaw[first - pull : -1] + 180.0) % 360.0 - 180.0)
        peak = float(slip.max(initial=0.0))
        shortfall = float((target - yaw[-1] + 180.0) % 360.0 - 180.0)
        # A cascade straight to zero is not a partial carry. Require a
        # sustained interval in which some cups still draw the box inward.
        partial = _runs((n[first:off] > 0) & (n[first:off] < MIN_SEALS), first)
        weak_drag = any(b - a >= 150 and q[b, -6] - q[a, -6] > 0.020 for a, b in partial)
        result.update(
            held=bool(
                initial
                and weak_drag
                and not probes
                and losses[-1][1] == off
                and shortfall >= 5.0
                and peak > 6.0
            ),
            released=bool(pulse and vent),
            turn=angle > 40.0,
            shortfall_deg=round(shortfall, 6),
            max_slip_deg=round(peak, 6),
        )
        return result

    # The controller presses before its test draw. A new seal can therefore
    # predate start_i. A failed draw must actually lose its grip again.
    required = 1 if mode == "regrip" else 2
    if not initial or len(probes) != required:
        return result
    touch = touch[:, 1]
    previous = first
    verified = []
    for j, probe in enumerate(probes):
        start, stop = probe["start_i"], probe["end_i"]
        final = j == len(probes) - 1
        if not (
            type(start) is int
            and type(stop) is int
            and max(detected, previous) < start < stop <= off
            and isinstance(probe.get("followed"), (bool, np.bool_))
            and probe["followed"] == final
        ):
            return result
        # A real withdrawal and return to the side must separate the attempts.
        clear = _runs(~touch[previous:start] & (n[previous:start] == 0), previous)
        if not clear or max(b - a for a, b in clear) < 80:
            return result
        back = clear[-1][1]
        reseal = np.flatnonzero(n[back:stop] >= MIN_SEALS)
        if not len(reseal) or not touch[back:stop].any():
            return result
        again = back + int(reseal[0])
        # Recompute the projected draw from the free joint. Sensor data can
        # differ slightly at the controller's 22 mm / 5 degree boundary.
        travel_pad = a["pads"][stop, 1, :2] - a["pads"][start, 1, :2]
        draw = float(
            (q[stop, -7:-5] - q[start, -7:-5]) @ travel_pad / max(np.linalg.norm(travel_pad), 1.0e-8)
        )
        change = abs(yaw[stop - pull] - yaw[start - pull])
        if final:
            if (
                n[again:off].min() < MIN_SEALS
                or not (force[again:off, 1] > 0).any()
                or draw <= 0.020
                or change >= 6.0
            ):
                return result
        else:
            lost = np.flatnonzero(n[again:stop] < MIN_SEALS)
            if not len(lost) or draw > 0.024:
                return result
        verified.append(
            dict(
                start_i=start,
                end_i=stop,
                followed=final,
                reseal_i=again,
                draw_mm=round(1000 * draw, 6),
                clear_ms=max(b - a for a, b in clear),
            )
        )
        previous = stop
    result.update(held=True, probes=verified)
    return result


def release(episode):
    """Enforce the normal peel after a regrip, or clear withdrawal after complete loss."""
    a, ev = episode.data, episode.events
    rules = TurnBox()
    if "suction_recovery" not in ev:
        return rules.release(episode)
    evidence = transport(a, ev)
    require(evidence["held"] and evidence["released"], "invalid recovery before withdrawal")
    off, end = ev["off_i"], ev["peel_end_i"]
    n = a["sealed"][:, 1].sum(axis=1)
    if n[off]:
        # Keep every loaded peel test, starting with the last continuous grip.
        last = np.flatnonzero(n[:off] == 0)[-1] + 1
        return rules.release(Episode(episode.model, a, dict(ev, pull_i=int(last))))

    require(
        evidence["mode"] == "partial"
        and not n[off:].any()
        and not a["vac_force"][off:].any()
        and (a["vac_force"] >= 0).all(),
        "residual suction after loss",
    )
    normal = a["right_normal"][off : end + 1]
    angle = np.unwrap(np.arctan2(normal[:, 2], normal[:, 0]))
    peel = np.degrees(angle - angle[0])
    retreat = -(a["pads"][off : end + 1, 1] - a["pads"][off, 1]) @ normal[0]
    shift = np.linalg.norm(a["qpos"][off : end + 1, -7:-5] - a["qpos"][off, -7:-5], axis=1).max()
    require(
        peel[-1] >= rules.min_peel_deg
        and (np.maximum.accumulate(peel) - peel).max() < 0.1
        and retreat[-1] >= 0.005
        and not a["touch"][end, 1],
        "incomplete withdrawal",
    )
    require(shift < 0.003, "box dragged during withdrawal")
    return dict(peel_deg=float(peel[-1]), box_shift_mm=float(shift * 1000), detached_before_vent=True)
