"""Signed separation of K200 collision proxies at every recorded physics step."""
from itertools import combinations, product

import mujoco as mj
import numpy as np


def _groups(m):
    """Each entry is an independently reported minimum. Cup–carton contact is allowed."""
    structure = [m.geom(i).name for i in range(m.ngeom)
                 if m.geom_group[i] == 3 and m.geom(i).name.startswith('table_')
                 and m.geom(i).name != 'table_surface']
    if not structure:
        raise ValueError('Missing table collision geometry')
    obstacles = structure + ['floor'] + [m.geom(i).name for i in range(m.ngeom)
                                         if m.geom(i).name.startswith('cell_hull_')]
    carton = ['carton_collision']
    groups, arms = {}, []
    for side in 'LR':
        links = [f'hull_Base_{side}'] + [f'hull_Link{j}_{side}' for j in range(1, 8)]
        shell = [f'shell_{side}_{part}' for part in ('mount', 'rail', 'elbow')]
        shell.append(f'spacer_{side}')  # Include the adapter even with contacts masked.
        cups = [f'cup_{side}_{j:02d}' for j in range(14)]
        hand = shell + cups
        arm = links + hand
        arms.append(arm[1:])  # The two fixed shoulder sockets never move.
        # The URDF hulls overlap at attached joints and inside the 5/6/7 wrist.
        # Link 7 carries its own rigid tool; Link 6 can move relative to it.
        groups[side + '_nonadjacent_links'] = [
            (links[i], links[j]) for i, j in combinations(range(len(links)), 2)
            if j - i > 1 and (i, j) != (5, 7)]
        groups[side + '_tool_to_arm'] = list(product(hand, links[:-1]))
        opposite = 'R' if side == 'L' else 'L'
        chassis = ['mast_collision', 'base_collision', f'hull_Base_{opposite}']
        groups[side + '_distal_to_chassis'] = list(product(arm[3:], chassis))
        groups[side + '_proximal_to_chassis'] = list(product(arm[1:3], chassis))
        groups[side + '_noncup_to_box'] = list(product(links + shell, carton))
        groups[side + '_arm_to_deck'] = list(product(arm, ['table_surface']))
        groups[side + '_arm_to_obstacles'] = list(product(arm, obstacles))
    groups['arm_to_arm'] = list(product(*arms))
    groups['box_to_table_structure'] = list(product(carton, structure))
    return groups


def audit_clearances(m, qpos, dt=0.001):
    """Return minimum signed distances in mm and nearest points in world metres.

    Checks every supplied pose, independently of MuJoCo contact masks. Reject a
    touch or penetration in any group, including a single-frame event. This is
    an audit of the sampled poses and modeled collision geometry.
    """
    qpos = np.asarray(qpos)
    if qpos.ndim != 2 or qpos.shape[1] != m.nq or not len(qpos) or not np.isfinite(qpos).all():
        raise ValueError(f'Expected nonempty finite qpos with {m.nq} columns')
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError('Invalid sample interval')
    groups = _groups(m)
    keys = list(groups)
    pairs = [(m.geom(a).id, m.geom(b).id, k)
             for k, values in enumerate(groups.values()) for a, b in values]
    a, b, group = np.array(pairs).T
    best = np.full(len(groups), np.inf)
    hits = {}
    d = mj.MjData(m)
    segment = np.empty(6)
    # For each block, bound the movement of *every point* of each collision
    # proxy from its middle pose. ||R - R0||_F / sqrt(2) equals 2 sin(theta/2).
    # A previously measured distance minus both motion bounds is a lower bound
    # for the whole block. No interpolation or assumed speed limits are needed.
    ids = np.unique(np.r_[a, b])
    local, radius = m.geom_aabb[ids], m.geom_rbound[ids]
    size = 256
    xyz = np.empty((size, len(ids), 3))
    mat = np.empty((size, len(ids), 9))
    lower = np.empty((m.ngeom, 3))
    upper = np.empty_like(lower)
    delta = np.empty(m.ngeom)

    for start in range(0, len(qpos), size):
        block = qpos[start:start+size]
        mid = len(block) // 2
        p, r = xyz[:len(block)], mat[:len(block)]
        for i, pose in enumerate(block):
            d.qpos[:] = pose
            mj.mj_fwdKinematics(m, d)
            p[i] = d.geom_xpos[ids]
            r[i] = d.geom_xmat[ids]
        dp = p - p[mid]
        dr = r - r[mid]
        move = np.sqrt(np.einsum('ijk,ijk->ij', dp, dp))
        move += radius * np.sqrt(.5 * np.einsum('ijk,ijk->ij', dr, dr))
        delta[ids] = move.max(axis=0)
        rot = r[mid].reshape(-1, 3, 3)
        center = p[mid] + np.einsum('ijk,ik->ij', rot, local[:, :3])
        width = np.einsum('ijk,ik->ij', abs(rot), local[:, 3:])
        lower[ids], upper[ids] = center - width, center + width
        gap = np.maximum(0., np.maximum(lower[a] - upper[b], lower[b] - upper[a]))
        threshold = best[group] + delta[a] + delta[b] + 1e-10
        possible = np.flatnonzero(np.einsum('ij,ij->i', gap, gap) <= threshold**2)
        d.qpos[:] = block[mid]
        mj.mj_fwdKinematics(m, d)
        # The best middle-frame separation is an upper bound on a group's
        # minimum. Keep every possible collision even if mid is penetrating.
        distances = np.array([mj.mj_geomDistance(m, d, *pairs[j][:2], 100., None)
                              for j in possible])
        limit = best.copy()
        np.minimum.at(limit, group[possible], np.maximum(distances, 0.))
        reach = delta[a[possible]] + delta[b[possible]]
        candidates = [pairs[j] for j in possible[distances - reach <= limit[group[possible]] + 1e-10]]
        if not candidates:
            continue
        for i, pose in enumerate(block, start):
            d.qpos[:] = pose
            mj.mj_fwdKinematics(m, d)
            for u, v, k in candidates:
                dist = mj.mj_geomDistance(m, d, u, v, 100., segment)
                if dist < best[k]:
                    row = dict(frame=i, time_s=float(i*dt), distance_mm=1000*dist,
                               geoms=[m.geom(u).name, m.geom(v).name],
                               points_m=segment.reshape(2, 3).tolist())
                    if dist <= 0:
                        raise ValueError(f'Collision in {keys[k]} {row}')
                    hits[keys[k]] = row
                    best[k] = dist
    return hits
