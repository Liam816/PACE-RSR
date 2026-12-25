"""Cheap spawn, backpressure and exclusive GPU tests without CUDA or a simulator."""

import json
import os
import time
import unittest
from concurrent.futures.process import BrokenProcessPool
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from foundation.execution import (
    devices,
    render_devices,
    resources,
    run_tasks,
    scheduler,
)


def _inspect(item):
    return (
        item,
        os.getpid(),
        os.environ["PSR_BACKEND"],
        os.getenv("PSR_DEVICE"),
        os.environ["OPENBLAS_NUM_THREADS"],
        os.environ["PSR_RENDER_THREADS"],
    )


def _both_devices(task):
    directory, i = task
    value = _inspect(i)
    (directory / value[3]).touch()
    deadline = time.monotonic() + 10
    while len(list(directory.iterdir())) < 2:
        if time.monotonic() > deadline:
            raise RuntimeError("Both device workers must be active")
        time.sleep(0.01)
    return value


def _transient(path):
    if not path.exists():
        path.touch()
        raise OSError("temporary")
    return True


def _fail(value):
    raise ValueError(value)


class TestExecution(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        for key in list(os.environ):
            if key.startswith("PSR_"):
                del os.environ[key]
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.journal = self.directory / "run.jsonl"

    def events(self):
        return [json.loads(line) for line in self.journal.read_text().splitlines()]

    def test_cpu_uses_spawn_and_preserves_environment(self):
        os.environ.update(
            PSR_BACKEND="optix", PSR_DEVICE="9", OPENBLAS_NUM_THREADS="64", PSR_RENDER_THREADS="1"
        )
        with patch.object(
            scheduler.multiprocessing, "get_context", wraps=scheduler.multiprocessing.get_context
        ) as context:
            rows = run_tasks(_inspect, range(3), workers=1, stage="physics")
        context.assert_called_with("spawn")
        self.assertNotEqual(rows[0][1], os.getpid())
        self.assertEqual([r[0] for r in rows], [0, 1, 2])
        self.assertEqual({r[2:] for r in rows}, {("embree", None, "1", "1")})
        self.assertEqual(os.environ["PSR_BACKEND"], "optix")
        self.assertEqual(os.environ["OPENBLAS_NUM_THREADS"], "64")
        self.assertEqual(os.environ["PSR_DEVICE"], "9")

    def test_one_persistent_process_per_selected_gpu(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-abc,GPU-def,GPU-ghi"
        tasks = [(self.directory, i) for i in range(10)]
        with patch.object(scheduler, "reservation", return_value=nullcontext()) as reserve:
            rows = run_tasks(_both_devices, tasks, workers=8, stage="render", devices=(2, 0))
        reserve.assert_called_once_with((2, 0))
        self.assertEqual([r[0] for r in rows], list(range(10)))
        self.assertEqual({r[2] for r in rows}, {"optix"})
        self.assertEqual({r[3] for r in rows}, {"0", "2"})
        self.assertEqual(len({r[1] for r in rows}), 2)
        self.assertEqual(len({(r[1], r[3]) for r in rows}), 2)
        self.assertNotIn("PSR_DEVICE", os.environ)

    def test_errors_and_bounded_retries(self):
        options = {"workers": 1, "stage": "toy", "journal": self.journal, "retries": 1}
        self.assertEqual(run_tasks(_transient, [self.directory / "attempt"], **options), [True])
        self.assertEqual([e["event"] for e in self.events() if "index" in e], ["retry", "finished"])
        with self.assertRaisesRegex(ValueError, "bad"):
            run_tasks(_fail, ["bad"], **options)
        self.assertEqual(self.events()[-1]["event"], "failed")
        with self.assertRaises(BrokenProcessPool):
            run_tasks(os._exit, [4], **options)
        self.assertEqual(self.events()[-1]["event"], "failed")

    def test_process_creation_resource_error(self):
        with patch.object(scheduler, "ProcessPoolExecutor") as executor:
            pool = executor.return_value.__enter__.return_value
            pool.submit.side_effect = BlockingIOError("Cannot start worker")
            with self.assertRaisesRegex(BlockingIOError, "Cannot start worker"):
                run_tasks(abs, [-1], workers=1, stage="toy", journal=self.journal)
        self.assertEqual(self.events()[-1]["event"], "failed")

    def test_process_and_thread_budgets(self):
        with patch.object(resources.os, "sched_getaffinity", return_value=set(range(10)), create=True):
            self.assertEqual(resources.logical_cpus(0.7), 7)
        os.environ.update(PSR_RENDER_THREADS="128", CUDA_VISIBLE_DEVICES="GPU-abc")
        with scheduler._worker_environment(2, False, 7):
            self.assertEqual(os.environ["PSR_RENDER_THREADS"], "2")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(os.environ["PSR_RENDER_THREADS"], "128")
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "GPU-abc")

    def test_stops_new_tasks_under_pressure(self):
        samples = [(True, {"cpu": 0.9}), (False, {"cpu": 0.1})]
        with (
            patch.object(
                resources.HostMonitor,
                "sample",
                side_effect=lambda: samples.pop(0) if len(samples) > 1 else samples[0],
            ),
            patch.object(scheduler, "sleep") as sleep,
        ):
            self.assertEqual(run_tasks(abs, [-1], workers=1, stage="toy", journal=self.journal), [1])
        sleep.assert_called_once_with(1)
        loads = [e for e in self.events() if e["event"] == "load"]
        self.assertEqual([(e["paused"], e["running"]) for e in loads[:2]], [(True, 0), (False, 0)])

    def test_cpu_and_memory_counters(self):
        frames = [(100, 50, 0.4), (200, 61, 0.4), (300, 149, 0.8), (400, 235, 0.6)]
        os.environ.update(PSR_CPU_LIMIT=".7", PSR_MEMORY_LIMIT=".7")
        with (
            patch.object(resources, "_linux", side_effect=frames),
            patch.object(resources.sys, "platform", "linux"),
            patch.object(resources, "sleep"),
        ):
            monitor = resources.HostMonitor()
            self.assertEqual([monitor.sample()[0] for _ in range(3)], [True, True, False])
        os.environ["PSR_CPU_LIMIT"] = "70"
        with self.assertRaisesRegex(ValueError, "PSR_CPU_LIMIT"):
            resources.HostMonitor()

    def test_nvenc_reserves_devices_only_for_encoding(self):
        os.environ.update(PSR_ENCODER="nvenc", PSR_DEVICES="2,4", PSR_BACKEND="embree")
        self.assertEqual(render_devices(), (2, 4))
        with scheduler._worker_environment(1, True, 3):
            self.assertEqual(os.environ["PSR_BACKEND"], "embree")
            self.assertEqual(os.environ["PSR_ENCODER"], "nvenc")
        with scheduler._worker_environment(1, False, 3):
            self.assertEqual(os.environ["PSR_ENCODER"], "x264")
            self.assertEqual(render_devices(), ())
        self.assertEqual(os.environ["PSR_ENCODER"], "nvenc")

    def test_devices_default_and_whitelist(self):
        self.assertEqual(render_devices(), ())
        os.environ["PSR_BACKEND"] = "optix"
        self.assertEqual(render_devices(), (0,))
        os.environ["PSR_DEVICES"] = "2,0,5"
        self.assertEqual(render_devices(2), (2, 0))
        for bad in ("2,-1", "2,2", "one", "2,"):
            os.environ["PSR_DEVICES"] = bad
            with self.assertRaises(ValueError):
                render_devices()
        with self.assertRaises(ValueError):
            run_tasks(abs, [-1], workers=2, stage="toy", devices=(0, 0))

    def test_busy_gpu_refusal_and_reservation(self):
        with patch.object(devices.subprocess, "check_output", side_effect=["999", "", "50"]):
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "busy"):
                    devices._check_idle("GPU-000")
        os.environ["PSR_ALLOW_BUSY_GPU"] = "1"
        with (
            patch.object(devices, "_gpu_uuid", return_value=f"GPU-{uuid4()}"),
            patch.object(devices, "Path", return_value=self.directory),
            patch.object(devices, "_check_idle") as check,
        ):
            with (
                devices.reservation([1]),
                self.assertRaisesRegex(RuntimeError, "Another PSR"),
                devices.reservation([1]),
            ):
                self.fail("GPU lock should have been held")
            with devices.reservation([1]):
                check.assert_not_called()


if __name__ == "__main__":
    unittest.main()
