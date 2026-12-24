"""Collect a quota of accepted diverse episodes. Keep every unsuccessful attempt."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

from build import D
from preferences import (add_arm_paths_option, add_kvdb_option, prepare_head,
                         wants_kvdb, write_arm_paths)
from .batch import save
from .collect_varied import trial
from .setups import Setup, check_layout, draw, mixed_layout


def plan(first, layout_seed, count):
    result = []
    seed = layout_seed
    while len(result) < count:
        size = min(9, count-len(result))
        group = mixed_layout(first+len(result), size, seed)
        # Balance the final partial block of four across all pickup panels.
        if size == 4 and (len({cfg.grip for cfg in group}) != 4 or
                          sum(cfg.opposite for cfg in group) != 1):
            seed += 1
            continue
        check_layout([(cfg, draw(first+len(result)+i,cfg)[0]) for i,cfg in enumerate(group)])
        for cfg in group:
            result.append(dict(slot=len(result)+1,seed=first+len(result),layout_seed=seed,
                               setup=asdict(cfg)))
        seed += 1
    return result


def collect(task):
    root, item, count, max_attempts = task
    cfg = Setup(**item['setup'])
    slot = item['slot']
    attempts = []
    final = root/f'{slot:02}'
    for attempt in range(max_attempts):
        seed = item['seed'] + attempt*count
        stage = root/'attempts'/f'{slot:02}-{seed}'
        folder = stage if stage.exists() or not final.exists() else final
        if (folder/'trajectory.npz').is_file():
            result = json.loads((folder/'summary.json').read_text())
            if result['seed'] != seed or result['setup'] != asdict(cfg):
                raise ValueError(f'Attempt mismatch for {slot}, seed {seed}')
        else:
            if folder.exists():
                raise ValueError(f'Incomplete attempt in {folder}. Preserve it before resuming.')
            result = trial((stage,seed,None,'diverse',cfg))
        attempts.append(dict(seed=seed, failures=result['failures'], success=result['success']))
        save(root/'attempts'/f'{slot:02}.json',attempts)
        if result['success']:
            if not final.exists():
                # Rebase relative assets before publishing the slot one level up.
                xml = stage/'scene.xml'
                tree = ET.parse(xml)
                tree.find("compiler").set("assetdir",os.path.relpath(D, final)+"/")
                tree.write(xml,encoding="unicode")
                stage.rename(final)
            print('Accepted slot',slot,'seed',seed,'attempts',len(attempts),flush=True)
            return result
    raise RuntimeError(f'No accepted rollout for slot {slot} after {max_attempts} attempts')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--count",type=int,default=40)
    p.add_argument("--first",type=int,default=2026122400)
    p.add_argument("--layout-seed",type=int,default=20261224)
    p.add_argument("--jobs",type=int,default=3)
    p.add_argument("--max-attempts",type=int,default=10)
    p.add_argument("--resume",action="store_true")
    add_kvdb_option(p)
    add_arm_paths_option(p)
    args = p.parse_args()
    if wants_kvdb(args):
        from .kvdb import label_python
        label_python()
        prepare_head()
    if not (1 <= args.count <= 99) or min(args.jobs,args.max_attempts)<1:
        p.error("count must be 1..99 and jobs and attempts must be positive")
    root = args.output.resolve()
    layout = plan(args.first,args.layout_seed,args.count)
    if args.resume:
        if layout != json.loads((root/'plan.json').read_text()):
            p.error('Mismatched plan')
    else:
        root.mkdir(parents=True)
        (root/'attempts').mkdir()
        save(root/'plan.json',layout)
    with ProcessPoolExecutor(args.jobs) as pool:
        rows=list(pool.map(collect, [(root,item,args.count,args.max_attempts) for item in layout]))
    for offset in range(0,len(rows),9):
        cases = [(Setup(**r['setup']),draw(r['seed'],Setup(**r['setup']))[0])
                 for r in rows[offset:offset+9]]
        check_layout(cases)
    attempts = [json.loads((root/'attempts'/f"{item['slot']:02}.json").read_text()) for item in layout]
    save(root/'batch.json',dict(passed=len(rows),total=len(rows),first=args.first,
                                setup_seed=args.layout_seed,attempt_count=sum(map(len,attempts)),
                                attempts=attempts,trials=rows))
    write_arm_paths(args, root)
    from .setup_audit import audit as audit_setups
    audit_setups(root)
    if wants_kvdb(args):
        from .kvdb_dataset import export
        export(root, D/'results/kvdb'/f'marvin_{root.name}_kvdb',
               expect=args.count, render_missing=True)


if __name__=='__main__':
    main()
