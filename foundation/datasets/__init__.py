"""Common clocks for simulated observations and dataset writers."""


def sample_steps(time, *, physics_hz, fps):
    """Index the last completed physics state for each exposure on a half-open clock."""
    import numpy as np

    if not (type(physics_hz) is int and type(fps) is int and 0 < fps <= physics_hz):
        raise ValueError("Expected integer rates with 0 < fps <= physics_hz")
    time = np.asarray(time)
    if (time.ndim != 1 or len(time) < 2 or time[0] != 0 or
            not np.allclose(np.diff(time), 1 / physics_hz, rtol=0, atol=1e-10)):
        raise ValueError("Invalid rollout time base")
    count = round(time[-1] * fps)
    if count < 1:
        raise ValueError("Empty video")
    return np.arange(count, dtype=np.int64) * physics_hz // fps
