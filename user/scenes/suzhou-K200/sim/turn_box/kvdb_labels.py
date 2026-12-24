"""Serialize Marvin labels in a separate Python with PyArrow and LZ4."""
from pathlib import Path
import pickle
import sys

import lz4.frame
import numpy as np
import pyarrow as pa


def episode(source):
    with np.load(source, allow_pickle=False) as data:
        columns = dict(data)
    n = len(columns["joint_state"])
    if not n or not np.all(columns["episode.success"] == 1):
        raise ValueError(f"Missing or unsuccessful trajectory in {source}")
    poses = [{key: values[i].copy() for key, values in columns.items()} for i in range(n)]
    return dict(index=[pa.scalar(i, type=pa.int64()) for i in range(n)],
                pose=poses, is_success=True)


def write(source, output):
    sources = sorted(source.glob("*.npz")) if source.is_dir() else [source]
    if not sources:
        raise ValueError("Empty episode list")
    payload = pickle.dumps([episode(path) for path in sources], protocol=5)
    output.write_bytes(lz4.frame.compress(payload))
    del payload
    # Only read our own file in the private staging directory.
    saved = pickle.loads(lz4.frame.decompress(output.read_bytes()))
    for item, path in zip(saved, sources, strict=True):
        with np.load(path, allow_pickle=False) as data:
            n = len(data["joint_state"])
            if (not item["is_success"] or len(item["pose"]) != n or
                    item["index"] != [pa.scalar(i, type=pa.int64()) for i in range(n)]):
                raise ValueError(f"Invalid episode-local indices or success flag for {path}")
            for key, values in data.items():
                np.testing.assert_array_equal(np.stack([row[key] for row in item["pose"]]),
                                              values, strict=True, err_msg=f"{path} {key}")


if __name__ == "__main__":
    write(Path(sys.argv[1]), Path(sys.argv[2]))
