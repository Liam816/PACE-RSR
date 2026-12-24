"""Full K200 RGB-D rollouts, from infeed through label presentation to Home."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import os
from pathlib import Path
import shutil
import subprocess
import sys

from preferences import add_arm_paths_option, add_kvdb_option, wants_kvdb, write_arm_paths
from turn_box import kvdb
from turn_box.kvdb_dataset import pack_dataset
from . import assets, dataset
from .align import PROFILE


def run(name, *args):
    subprocess.run([sys.executable, '-m', 'rgbd9.' + name, *map(str,args)], check=True)


def prepare(delivery, existing, layout_only=False):
    sim = assets.SIM
    if not existing and (delivery is not None or not all(assets.available(i) for i in range(1,10))):
        run('assets', delivery or assets.DELIVERY)
    if layout_only:
        return
    if not all((sim/path).is_file() for path in (
            'dec23.xml','results/dec23/capture.npz','results/dec23/head.mp4','work/capture23/track.npz')):
        subprocess.run([sys.executable,'main.py','--mode','render','--layout','six-view','--strict'],
                       cwd=sim.parent, env=dict(os.environ, PSR_PROFILE='reference'), check=True)
    subprocess.run(['sh','rgbd9/build.sh'],check=True)
    if not PROFILE.is_file() or not PROFILE.with_name('alignment.jpg').is_file():
        run('align')
    run('assets','--verify')


def render_head(folder):
    if not (folder/'video.json').exists():
        run('render','--folder',folder.parent,'--only',int(folder.name))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('delivery', nargs='?', type=Path, help='Directory containing the nine scans')
    parser.add_argument('--folder','--output', type=Path, help='Batch directory relative to sim/')
    parser.add_argument('--jobs',type=int,default=2)
    parser.add_argument('--seed',type=int,default=2468, help='Seed for the nine stratified poses')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify',action='store_true',help='Re-integrate and validate an existing batch')
    mode.add_argument('--resume',action='store_true',help='Finish a saved physics batch, including missing videos')
    mode.add_argument('--layout-only', action='store_true',
                      help='Preview sampled poses and labels without running the robot or exporting data')
    add_kvdb_option(parser)
    add_arm_paths_option(parser)
    args = parser.parse_args()
    if args.jobs<1 or args.seed<0:
        parser.error('Use a positive worker count and nonnegative seed.')
    existing = args.verify or args.resume
    if existing and args.delivery:
        parser.error('Existing batches use the installed scans.')
    root = args.folder or (dataset.FULL.with_name('rgbd9-layout') if args.layout_only else dataset.FULL)
    if not existing and args.folder is None and root.exists():
        root = root.with_name(root.name + datetime.now().strftime('-%Y%m%d-%H%M%S'))
    root = root.resolve()
    if existing and not (root/'batch.json').is_file():
        parser.error('Specify --folder with a completed physics batch.')
    if not existing and root.exists():
        parser.error('Choose a new batch directory, --verify or --resume.')
    if args.layout_only:
        if args.kvdb or args.arm_paths:
            parser.error('Layout preview has no trajectories to export.')
        from .sequence import preview
        prepare(args.delivery, False, layout_only=True)
        preview(root, args.seed)
        return
    export = wants_kvdb(args)
    target = assets.SIM/'results/kvdb'/f'marvin_{root.name}_kvdb'
    if export:
        if target.exists() or (root / (target.name + '.zip')).exists():
            parser.error(f'Existing KVDB will not be replaced: {target}')
        kvdb.label_python()
    print('Batch', root, 'KVDB', export, flush=True)
    prepare(args.delivery, existing)
    common = ('--folder',root)
    if not existing:
        run('full',*common,'--jobs',args.jobs,'--seed',args.seed)
    run('full',*common,'--jobs',args.jobs,'--verify')
    for src in (PROFILE, PROFILE.with_name('alignment.jpg')):
        dest = root/src.name
        if not dest.is_file():
            shutil.copy2(src,dest)
    run('sequence',*common)
    run('labels',*common)
    if not args.verify:
        with ProcessPoolExecutor(min(9,args.jobs)) as pool:
            list(pool.map(render_head,[root/f'{i:02d}' for i in range(1,10)]))
    run('labels',*common,'--video')
    if not args.verify:
        run('mosaic',root,'--still',16.6)
    write_arm_paths(args, root)
    run('archive',*common)
    if export:
        published = dataset.export(root, target=target)
        print('Verified', pack_dataset(published, root))
    print('Verified',root/'K200-nine.mp4')


if __name__=='__main__':
    main()
