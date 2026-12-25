"""Run via python -m unittest foundation.rendering.backends.optix.test_optix.

Set PSR_OPTIX_TEST_DIR to a compiled scene work directory on GPU machines.
"""

import ctypes as C
import os
import unittest
from unittest.mock import patch

import numpy as np

from . import create_session, probe


class Stub:
    """Record host submissions without loading GPU libraries or kernels."""

    def __init__(self):
        self.submissions = []
        self.closed = 0

    def psr_create(self, device, program, size, handle):
        C.cast(handle, C.POINTER(C.c_void_p))[0] = 13

    def psr_start(self, handle, hdr):
        self.hdr = hdr

    def psr_add(self, handle, arrays, sizes):
        self.submissions.append((list(sizes), C.c_ubyte.from_address(arrays[7]).value))

    def psr_depth(self, handle, args, width, height):
        self.shape = width, height
        self.directions = args[2]

    def psr_materials(self):
        return True

    def psr_shade(self, handle, args):
        self.calibration = [args[i] for i in (1, 2, 6, 7)]

    def psr_paint(self, *args):
        pass

    def psr_destroy(self, handle):
        self.closed += 1


def mesh(session, motion, z):
    v = np.array([[-1, -1, z], [1, -1, z], [0, 1, z]], np.float32)
    n = np.array([[0, 0, 1]], np.float32)
    uv = np.array([[0, 0, 0], [1, 0, 0], [.5, 1, 0]], np.float32)
    tri = np.array([[0, 1, 2]], np.int32)
    normals = np.zeros_like(tri)
    mat = np.array([.3, .5, .8, .12, .3, 0], np.float32)
    tex = np.full((2, 4, 3), 96, np.uint8)
    session.add(v, n, uv, tri, normals, tri, mat, [tex, tex, tex], motion)
    return v, tex


def scene(n):
    poses = np.tile(np.eye(3, 4, dtype=np.float32), (n, 1, 1))
    eye = np.array([0, 0, 2], np.float32)
    dirs = np.zeros((7, 11, 3), np.float32)
    dirs[..., 2] = -1.
    return poses, eye, dirs, np.empty((7, 11), np.float32), np.empty((7, 11), np.int32)


class HostTests(unittest.TestCase):
    def setUp(self):
        self.stub = Stub()
        with patch(__package__ + "._library", return_value=(self.stub, b"ptx")):
            self.s = create_session(library_dir="work", device=0)
        self.addCleanup(self.s.close)
        self.s.start(None)

    def test_preprocessing_and_independent_indices(self):
        _, tex = mesh(self.s, 0, .25)
        self.assertFalse(self.stub.submissions)
        tex[...] = 55
        self.s.depth(*scene(1))
        self.s.depth(*scene(1))
        self.assertEqual(self.stub.submissions, [([3, 1, 3, 1, 4, 2, 0], 55)])
        self.assertEqual(self.stub.shape, (11, 7))
        with self.assertRaises(RuntimeError):
            mesh(self.s, 0, .7)
        with self.assertRaises(ValueError):
            self.s.refit_skin(0)
        self.s.close()
        self.s.close()
        self.assertEqual(self.stub.closed, 1)
        with self.assertRaises(RuntimeError):
            self.s.depth(*scene(1))

    def test_reject_invalid_buffers(self):
        args = list(scene(0))
        args[-1] = np.empty((1, 1), np.int32)
        with self.assertRaises(ValueError):
            self.s.depth(*args)
        with self.assertRaises(ValueError):
            self.s.depth(*scene(3))
        with self.assertRaises(RuntimeError):
            self.s.shade(())
        with self.assertRaises(ValueError):
            create_session(library_dir="work", device=-1)

    def test_readonly_calibration_refresh(self):
        poses, eye, dirs, dist, idx = scene(0)
        args = (poses, eye, dirs, dist, idx)
        sub = np.repeat(dirs[:, :, None, :], 4, axis=2)
        sensor = np.zeros((4, 3), np.float32)
        table = np.zeros((*dist.shape, 2), np.float32)
        inputs = (eye, dirs, sub, np.zeros_like(idx, dtype="B"), np.zeros(0, np.int32),
                  sensor, table, dirs.copy(), np.empty((*dist.shape, 4), np.float32),
                  np.empty_like(dirs), np.empty_like(dist))
        for i in (1, 2, 6, 7):
            inputs[i].flags.writeable = False
        self.s.depth(*args)
        self.assertEqual(self.stub.directions, dirs.ctypes.data)
        self.s.shade(inputs)
        self.assertEqual(self.stub.calibration,
                         [None, sub.ctypes.data, table.ctypes.data, inputs[7].ctypes.data])
        self.s.depth(*args)
        self.assertIsNone(self.stub.directions)
        self.s.shade(inputs)
        self.assertEqual(self.stub.calibration, [None] * 4)
        self.s.paint(poses, sensor, 1., 1, 1, np.empty_like(dirs, dtype="B"), None, -1)
        self.s.depth(*args)
        self.assertEqual(self.stub.directions, dirs.ctypes.data)
        table.flags.writeable = True
        self.s.shade(inputs)
        self.s.shade(inputs)
        self.assertEqual(self.stub.calibration[2], table.ctypes.data)

    def test_probe_uses_real_artifact_path(self):
        with self.assertRaises(RuntimeError):
            probe("/no/such/psr_optix_backend")


@unittest.skipUnless(os.getenv("PSR_OPTIX_TEST_DIR"), "Requires compiled OptiX and a free GPU")
class DeviceTests(unittest.TestCase):
    def setUp(self):
        self.s = create_session(library_dir=os.environ["PSR_OPTIX_TEST_DIR"],
                                device=int(os.getenv("PSR_DEVICE", "0")))
        self.addCleanup(self.s.close)
        self.s.start(None)

    def test_visibility_and_skin_refit(self):
        mesh(self.s, 1, 1.5)  # Excluded in moving-only pass
        mesh(self.s, 0, .5)
        vertices, _ = mesh(self.s, -1, .25)
        args = scene(3)
        poses, _, _, dist, idx = args
        self.s.depth(*args)
        np.testing.assert_array_equal(idx, 1)
        np.testing.assert_allclose(dist, 1.5, atol=1e-5)
        poses[1, 0, 3] = 3
        self.s.depth(*args)
        np.testing.assert_array_equal(idx, 2)
        np.testing.assert_allclose(dist, 1.75, atol=1e-5)
        vertices[:, 2] = 1
        self.s.refit_skin(2)
        self.s.depth(*args)
        np.testing.assert_allclose(dist, 1., atol=1e-5)
        vertices[:, 0] = 4 + vertices[:, 0]
        self.s.refit_skin(2)
        self.s.depth(*args)
        np.testing.assert_array_equal(idx, -1)
        np.testing.assert_array_equal(dist, 10.)

    def test_repeated_session_and_direction_change(self):
        for _ in range(4):
            s = create_session(library_dir=os.environ["PSR_OPTIX_TEST_DIR"],
                               device=int(os.getenv("PSR_DEVICE", "0")))
            try:
                s.start(None)
                mesh(s, 0, .5)
                poses, eye, dirs, dist, idx = scene(1)
                miss = np.zeros_like(dirs)
                dirs.flags.writeable = miss.flags.writeable = False
                for rays, expected in ((dirs, 0), (dirs, 0), (miss, -1), (dirs, 0)):
                    s.depth(poses, eye, rays, dist, idx)
                    np.testing.assert_array_equal(idx, expected)
            finally:
                s.close()
                s.close()

    def test_preview(self):
        mesh(self.s, 0, .7)
        poses, eye, dirs, _, _ = scene(1)
        sensor = np.vstack([eye, np.diag(np.array([1, 1, -1], np.float32))])
        rgb = np.empty_like(dirs, dtype=np.uint8)
        self.s.paint(poses, sensor, 7., 1, 1, rgb, None, -1)
        self.assertGreater(rgb.std(), 1)
        first = rgb.copy()
        self.s.paint(poses, sensor, 7., 1, 1, rgb, None, 0)
        np.testing.assert_array_equal(rgb, first)
        poses[0, 0, 3] = 3.
        self.s.paint(poses, sensor, 7., 1, 1, rgb, None, 0)
        self.assertFalse(np.array_equal(rgb, first))

    def test_optional_surface(self):
        if not self.s._lib.psr_materials():
            self.skipTest("No scene material plugin")
        mesh(self.s, 0, .5)
        args = scene(1)
        _, eye, dirs, dist, idx = args
        self.s.depth(*args)
        frame = np.vstack([np.array([0, 0, .5], np.float32), np.eye(3, dtype=np.float32)])
        layer = np.empty((*dist.shape, 4), np.float32)
        surface = np.zeros((*dist.shape, 2), np.float32)
        surface[..., 0] = 10.
        inputs = (eye, dirs, np.repeat(dirs[:, :, None, :], 4, axis=2), (idx >= 0).astype("B"),
                  np.array([8], np.int32), frame, surface, np.zeros_like(dirs), layer,
                  np.empty_like(dirs), np.empty_like(dist))
        for half in (None, np.ones(3, np.float32)):
            self.s.shade(inputs, half)
            np.testing.assert_array_equal(layer[..., 3], 1.)
            self.assertTrue(np.isfinite(layer).all())
            self.assertGreater(layer[..., :3].mean(), 0)
