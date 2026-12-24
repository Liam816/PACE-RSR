"""Read v1 measurement columns or extract them from the original recording."""
from hashlib import sha256

import numpy as np

from .source import BASE, SIM, WORK

SHAPES = {
    'timestamp': (2033,),
    'observation.state': (2033, 14),
    'observation.suction': (2033, 2),
    'observation.suction_valid': (2033, 2),
    'observation.source_time': (2033, 3),
    'observation.camera_time': (2033, 2),
}
URDF_DIGEST = "6204dbe25a496cd919f5b3882e46934ef3998bbec5d95712cadd2f33631c1060"


def load(dataset):
    urdf = SIM / 'robot.urdf'
    if sha256(urdf.read_bytes()).hexdigest() != URDF_DIGEST:
        raise ValueError('Robot URDF differs from the recording model')
    for camera in ('head', 'fisheye_1'):
        path = dataset / f'videos/observation.images.{camera}/chunk-000/file-000.mp4'
        if not path.is_file():
            raise FileNotFoundError(path)
    table = dataset / 'data/measurements.npz'
    if table.is_file():
        with np.load(table, allow_pickle=False) as arrays:
            return {name: arrays[name] for name in SHAPES}

    parquet = dataset / 'data/chunk-000/file-000.parquet'
    if not parquet.is_file():
        raise FileNotFoundError(f'Expected {table} or {parquet}')
    if (dataset / 'meta/model/robot.urdf').read_bytes() != urdf.read_bytes():
        raise ValueError('External recording and simulation use different kinematic models')
    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise SystemExit('Install pyarrow in the simulation environment or unset K200_DATASET') from error
    tab = pq.read_table(parquet, columns=list(SHAPES))
    return {name: np.asarray(tab[name].to_pylist()) for name in SHAPES}


def main():
    record = load(BASE)
    for name, shape in SHAPES.items():
        a = record[name]
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f'Invalid measurements in {name}, expected finite array {shape}')
    for name in ('observation.source_time', 'observation.camera_time'):
        if not np.all(np.diff(record[name][:, 0]) > 0):
            raise ValueError(f'Non-increasing measurement clock in {name}')
    WORK.mkdir(parents=True, exist_ok=True)
    np.savez(WORK/'record.npz', **record)
    print(len(record['timestamp']), 'frames, URDF matched')


if __name__ == '__main__':
    main()
