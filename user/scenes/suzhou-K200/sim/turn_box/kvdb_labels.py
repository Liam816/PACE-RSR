"""Serialize Marvin labels in a separate Python with PyArrow and LZ4."""

import argparse
import pickle
from itertools import repeat
from pathlib import Path

import lz4.frame
import numpy as np
import pyarrow as pa


def _columns(source):
    with np.load(source, allow_pickle=False) as data:
        columns = dict(data)
    n = len(columns["joint_state"])
    if not n or not np.all(columns["episode.success"] == 1):
        raise ValueError(f"Missing or unsuccessful trajectory in {source}")
    if any(len(column) != n for column in columns.values()):
        raise ValueError(f"Inconsistent column length in {source}")
    return columns


def episode(source):
    columns = _columns(source)
    n = len(columns["joint_state"])
    poses = [{key: values[i].copy() for key, values in columns.items()} for i in range(n)]
    return {
        "index": [pa.scalar(i, type=pa.int64()) for i in range(n)],
        "pose": poses,
        "is_success": True,
    }


def _check(item, path):
    with np.load(path, allow_pickle=False) as data:
        n = len(data["joint_state"])
        if (
            item["is_success"] is not True
            or len(item["pose"]) != n
            or item["index"] != [pa.scalar(i, type=pa.int64()) for i in range(n)]
        ):
            raise ValueError(f"Invalid episode-local indices or success flag for {path}")
        for key, values in data.items():
            np.testing.assert_array_equal(
                np.stack([row[key] for row in item["pose"]]),
                values,
                strict=True,
                err_msg=f"{path} {key}",
            )


class _AsList:
    """Store the iterable and let the standard reader construct a plain list."""

    def __init__(self, values):
        self.values = values

    def __reduce__(self):
        return list, (self.values,)


class _Episode:
    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        columns = _columns(self.path)
        # All reducers use standard types. No reference to this script, its
        # classes or the input files is needed on the training machine.
        rows = zip(*columns.values())
        poses = map(dict, map(zip, repeat(tuple(columns)), rows))
        indices = pa.array(np.arange(len(columns["joint_state"]), dtype="i8"))
        fields = {"index": _AsList(indices), "pose": _AsList(poses), "is_success": True}
        return dict, (fields,)


class _Batch:
    def __init__(self, sources):
        self.sources = sources

    def __reduce__(self):
        return list, (), None, map(_Episode, self.sources)


class _CheckBatch(pickle.Unpickler):
    """Read back our private staging file, checking and releasing each episode."""

    def __init__(self, stream, sources):
        super().__init__(stream)
        self.paths = iter(sources)

    def find_class(self, module, name):
        if (module, name) == ("builtins", "dict"):
            return self._checked_dict
        return super().find_class(module, name)

    def _checked_dict(self, values):
        # Frame dicts are built from zip iterators. Only the outer episode
        # constructor receives a mapping, once both lists have been restored.
        if not isinstance(values, dict):
            return dict(values)
        path = next(self.paths)
        _check(values, path)
        return path


def _write_stream(sources, output):
    with lz4.frame.open(output, "wb") as stream:
        writer = pickle.Pickler(stream, protocol=5)
        # The acyclic reducers above have no shared mutable state. Without
        # this, pickle keeps every episode alive in its cross-object memo.
        writer.fast = True
        writer.dump(_Batch(sources))
    with lz4.frame.open(output, "rb") as stream:
        if _CheckBatch(stream, sources).load() != sources or stream.read(1):
            raise ValueError("Invalid episode order or trailing label data")


def write(source, output, *, streaming=None):
    sources = sorted(source.glob("*.npz")) if source.is_dir() else [source]
    if not sources:
        raise ValueError("Empty episode list")
    if streaming is None:
        streaming = len(sources) > 10
    if streaming:
        _write_stream(sources, output)
        return
    payload = pickle.dumps([episode(path) for path in sources], protocol=5)
    output.write_bytes(lz4.frame.compress(payload))
    del payload
    # Only read our own file in the private staging directory.
    saved = pickle.loads(lz4.frame.decompress(output.read_bytes()))
    for item, path in zip(saved, sources, strict=True):
        _check(item, path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--streaming",
        action=argparse.BooleanOptionalAction,
        help="Stream one episode at a time (default above 10 episodes)",
    )
    args = cli.parse_args()
    write(args.source, args.output, streaming=args.streaming)
