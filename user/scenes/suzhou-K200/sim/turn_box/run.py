"""Generate a seeded, contact-driven demonstration. Publish only accepted episodes."""
import argparse
from preferences import add_arm_paths_option, add_kvdb_option, wants_kvdb, write_arm_paths
from dataclasses import asdict
import json
from pathlib import Path
import secrets
import tempfile

import mujoco as mj
import numpy as np

from build import DT, DEFORM
from constraints.core import ContactLog, Episode, require
from constraints.turn_box import TurnBox
from physics import record
from .controller import Policy
from .scene import OUT
from .task import prepare, sample
from .vision import bounds, facing, visibility, LABELS


def execute(model, commands, valves, events, rules):
    observer = ContactLog(model, len(commands))
    data = record(model, commands, valve_commands=valves, observe=observer, verbose=False)
    data.update(observer.data)
    episode = Episode(model, data, events)
    checks = rules.rules().validate(episode)
    del data["unexpected"]
    return data, checks


def visual_check(m, qpos, events, code):
    d = mj.MjData(m)
    label = next(item for item in LABELS if item["code"] == code)
    results = {}
    for label_time, tick in (("at_release",events["off_i"]), ("final",-1)):
        d.qpos[:] = qpos[tick]
        mj.mj_forward(m,d)
        heading = facing(d,label)
        visible = visibility(m,d,label)
        require(abs(heading) < 1 and visible >= .7, "label not facing the head camera")
        center = bounds(d).mean(axis=0)
        results[label_time] = dict(center_px=center.tolist(), label_error_deg=heading,
                                   visible_fraction=visible)
    require(abs(center[0]-319.5)<2, "failed to centre horizontally")
    return results


def simulate(folder, seed, rules=TurnBox()):
    start = sample(seed, rules)
    model = prepare(start, folder/"scene.xml")
    policy = Policy(model, start)
    policy.rotate()
    commands, valves = policy.finish()
    events = policy.events()
    data, checks = execute(model, commands, valves, events, rules)
    for step, reference in policy.checkpoints.items():
        require(np.max(abs(data["qpos"][step]-reference)) < 1e-8, "policy state mismatch")
    code = policy.detector.code
    checks["camera"] = visual_check(model,data["qpos"],events,code)
    summary = dict(seed=seed, start=asdict(start), limits=asdict(rules),
                   label=code, duration_s=data["time"][-1], dt=DT, events=events, checks=checks)
    np.savez_compressed(folder/"trajectory.npz", **data, **events, seed=seed, label_code=code)
    for name, content in (("metrics",summary), ("detection",policy.detector.trace),
                          ("plan_adaptive",asdict(policy.plan))):
        (folder/(name+".json")).write_text(json.dumps(content,indent=2,allow_nan=False)+"\n")
    return summary


def replay(folder, rules=TurnBox()):
    saved = json.loads((folder/"metrics.json").read_text())
    model = mj.MjModel.from_xml_path(str(folder/"scene.xml"))
    with np.load(folder/"trajectory.npz",allow_pickle=False) as source:
        events = {key:int(source[key]) for key in source.files if key.endswith("_i")}
        require(events==saved["events"] and str(source["label_code"])==saved["label"],
                "inconsistent trajectory metadata")
        data, checks = execute(model, source["ctrl"], source["valves"], events, rules)
        for key, value in data.items():
            np.testing.assert_allclose(value,source[key],rtol=0,atol=1e-9,err_msg=key)
        checks["camera"] = visual_check(model,data["qpos"],events,saved["label"])
        report = dict(samples=len(data["time"]), checked_fields=list(data),
                      max_position_error=float(abs(data["qpos"]-source["qpos"]).max()))
    (folder/"replay.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Replayed", report["samples"], "ticks. Max absolute error", report["max_position_error"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int)
    parser.add_argument("--verify",action="store_true",help="Reintegrate an existing episode")
    parser.add_argument("--film",action="store_true",help="Render a six-view review")
    add_kvdb_option(parser)
    add_arm_paths_option(parser)
    args = parser.parse_args()
    args.kvdb = wants_kvdb(args)
    if not DEFORM:
        parser.error("This task requires residual vacuum and elastic cups. Enable K200_CUP_DEFORMATION.")
    if args.verify and args.seed is None:
        parser.error("--verify requires --seed")
    if args.kvdb:
        from .kvdb import export, label_python
        python = label_python()
    seed = args.seed if args.seed is not None else secrets.randbits(32)
    folder = OUT/str(seed)
    if args.verify:
        replay(folder)
    else:
        if folder.exists():
            parser.error(f"Seed already saved in {folder}. Use --verify or a new seed.")
        OUT.mkdir(parents=True,exist_ok=True)
        print("Planning with seed",seed,flush=True)
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            summary = simulate(Path(tmp),seed)
            print(json.dumps(summary["checks"]["carton"],indent=2))
            Path(tmp).rename(folder)
    write_arm_paths(args, folder)
    if args.kvdb:
        export(folder, python)
    if args.film:
        from .film import compose
        compose(argparse.Namespace(trajectory=folder/"trajectory.npz", scene=folder/"scene.xml",
                                   fps=30, samples=1, rays=1, proof=False, out=folder))
    print(folder)


if __name__ == "__main__":
    main()
