"""Release diagnostics. The solver and renderers never import the baseline."""
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

SAMPLE = (0, 369, 420, 510, 564, 565, 583, 605, 640, 646, 741, 1085, 1260,
          1398, 1477, 1521, 1554, 1601, 1725, 2032)


def baseline():
    return json.loads(Path(__file__).with_name('reference.json').read_text())


def signature(a):
    # Compare decoded arrays, independently of NumPy's choice of zip encoding.
    return {name: {'sha256': sha256(value.tobytes()).hexdigest(),
                   'shape': list(value.shape),
                   'mean_abs': float(np.mean(np.abs(value))),
                   'peak_abs': float(np.max(np.abs(value)))}
            for name, value in sorted(a.items())}


def fingerprint(tile):
    # Exclude borders and captions. Keep only low-frequency luma.
    gray = cv2.cvtColor(tile[90:-30, 16:-16], cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (16, 10), interpolation=cv2.INTER_AREA)


def compare_states(a, deform):
    ref = baseline()
    sig = signature(a)
    original = ref['arrays']
    if set(original) != set(sig):
        raise ValueError('Unexpected capture arrays')
    common = {'time', 'physics_time', 'yaw_deg', 'pitch_deg', 'feedback', 'valves', 'valid'}
    keys = sorted(original if deform else common)
    exact = []
    for key in keys:
        new, old = sig[key], original[key]
        if new['shape'] != old['shape']:
            raise ValueError(f'Changed shape in {key}')
        if new['sha256'] == old['sha256']:
            exact.append(key)
        # Different CPUs can produce slightly different contact impulses.
        rtol = .1 if key in ('cup_force', 'sealed', 'compression', 'lateral') else .001
        for stat in ('mean_abs', 'peak_abs'):
            np.testing.assert_allclose(new[stat], old[stat], rtol=rtol, atol=1.e-7,
                                       err_msg=f'v1 regression in {key}.{stat}')
    yaw = a['yaw_deg'][list(SAMPLE)]
    np.testing.assert_allclose(yaw, ref['yaw_deg'], atol=.1, rtol=0)
    return dict(checked_arrays=keys, byte_identical_arrays=exact,
                sampled_yaw_max_error_deg=float(np.max(np.abs(yaw-ref['yaw_deg']))))


def compare_frames(frames, deform):
    # Rigid mode has no reference wrist deformation. Compare real cameras only.
    selected = list(range(6)) if deform else [3, 4]
    expected = np.array(baseline()['tiles'], dtype=np.int16)
    error = np.abs(np.asarray(frames, dtype=np.int16)-expected).mean(axis=(2, 3))
    maximum = error[:, selected].max(axis=0)
    if maximum.max() >= 8:
        raise ValueError(f'v1 six-view luma regression, peak MAE per checked tile {maximum}')
    return dict(checked_tiles=selected, peak_luma_mae=maximum.tolist())
