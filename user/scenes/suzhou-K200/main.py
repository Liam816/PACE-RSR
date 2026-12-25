"""Reproduce the K200 control experiment and the measured six-view recording."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parent
SIM = ROOT / 'sim'
CONFIG = json.loads((ROOT / 'config/v1.json').read_text())


def arguments():
    p = argparse.ArgumentParser(description='K200 v1.0 双臂转箱与六宫格实拍对照')
    p.add_argument('--mode', choices=('preview', 'all', 'simulate', 'replay', 'render', 'verify', 'live'),
                   default=CONFIG['mode'], help='四视角预览 / 全部 / 自由仿真 / 采集重建 / 从头渲染 / 校验成品 / 实时交互')
    p.add_argument('--layout', choices=('all', 'free', 'six-view'), default=CONFIG['layout'],
                   help='all、render 和 verify 模式的输出范围')
    p.add_argument('--cup-deformation', choices=('on', 'off'), help='逐杯形变总开关，默认 on')
    p.add_argument('--dataset', type=Path, help='同一录制的外部副本，默认用仓库内数据')
    p.add_argument('--at', type=float, help='预览时刻，0 至 24 秒，默认 6.5 秒')
    p.add_argument('--port', type=int, help='实时服务端口')
    p.add_argument('--open', action='store_true', help='实时模式自动打开本机浏览器')
    p.add_argument('--strict', action='store_true', help='要求已核验产物与原版本 SHA-256 完全相同')
    a = p.parse_args()
    if a.at is not None and (a.mode != 'preview' or not 0 <= a.at <= 24):
        p.error('--at 仅用于 preview，范围为 0 至 24 秒')
    if a.mode in ('preview', 'simulate', 'replay', 'live') and a.layout != 'all':
        p.error('--layout 用于 all、render 或 verify')
    if a.mode != 'live' and (a.open or a.port is not None):
        p.error('--open 和 --port 仅用于 live')
    if a.strict and a.mode in ('preview', 'live', 'replay'):
        p.error('严格哈希校验适用于 simulate、render、all、verify')
    return a


def run(a):
    from foundation.runtime import ffmpeg_dir
    env = os.environ.copy()
    for key in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONOPTIMIZE'):
        env.pop(key, None)
    env.update(PYTHONNOUSERSITE='1', PYTHONUNBUFFERED='1', PYTHONHASHSEED='0')
    env['PATH'] = os.pathsep.join([str(ffmpeg_dir(ROOT)), env['PATH']])
    deform = a.cup_deformation or env.get('K200_CUP_DEFORMATION', str(CONFIG['cup_deformation']))
    if deform.lower() not in ('on','true','1','off','false','0'):
        raise SystemExit('无效的 K200_CUP_DEFORMATION 开关')
    elastic = deform.lower() in ('on','true','1')
    env['K200_CUP_DEFORMATION'] = '1' if elastic else '0'
    dataset = a.dataset or Path(env.get('K200_DATASET') or CONFIG['dataset'])
    env['K200_DATASET'] = str((ROOT / dataset.expanduser()).resolve())
    out = SIM / 'results'
    if not elastic:
        out /= 'rigid'
    measured = out / 'dec23'
    timings = {}
    begin = monotonic()

    def step(name, *args):
        start = monotonic()
        print(f'\n[{start-begin:6.1f}s] {name}', flush=True)
        subprocess.run([sys.executable, *args], cwd=SIM, env=env, check=True)
        timings[name] = round(monotonic()-start, 2)

    def capture(stage):
        step('capture23.' + stage, '-m', 'capture23.' + stage)

    def free(stage):
        step(stage, stage + '.py')

    if a.mode == 'preview':
        free('build')
        step('preview', 'preview.py', '--at', str(a.at if a.at is not None else 6.5))
        return

    if a.mode == 'live':
        free('build')
        cmd = ['live.py']
        if a.port is not None:
            cmd += ['--port', str(a.port)]
        if a.open:
            cmd += ['--open']
        step('live', *cmd)
        return

    do_free = a.mode == 'simulate' or (a.mode != 'replay' and a.layout != 'six-view')
    do_capture = a.mode == 'replay' or (a.mode != 'simulate' and a.layout != 'free')
    films = a.mode in ('all', 'render', 'verify')
    refs = json.loads((ROOT/'config/reference.json').read_text())
    checks = {}

    def hashes(key, report):
        actual = json.loads(report.read_text())['sha256']
        comparison = {p: digest == refs[key].get(p) for p, digest in actual.items()}
        checks[key] = comparison
        different = [p for p, same in comparison.items() if not same]
        print(f'{key} · SHA-256 一致 {sum(comparison.values())}/{len(comparison)}', flush=True)
        if different:
            print('和参考文件存在字节差异，详见数值及画面校验报告', *different, sep='\n')
            if a.strict:
                raise SystemExit('严格回归校验失败')

    if do_free:
        if a.mode != 'verify':
            for stage in ('build', 'physics', 'test_cups', 'viewer'):
                free(stage)
        if films and elastic:
            if a.mode != 'verify':
                for stage in ('render', 'compose', 'closeup'):
                    free(stage)
            free('verify')
            report = out/'verification.json'
        else:
            step('verify-physics', '-c',
                 'import json,verify; r=verify.check(videos=False); '
                 '(verify.RESULTS/"physics-verification.json").write_text(json.dumps(r,indent=2)+"\\n")')
            report = out/'physics-verification.json'
        hashes('free' if elastic else 'rigid', report)

    if do_capture:
        if a.mode != 'verify':
            for stage in ('read', 'track', 'model', 'solve'):
                capture(stage)
        if films:
            if a.mode != 'verify':
                for stage in ('render', 'wrist', 'compare'):
                    capture(stage)
            capture('verify')
            if elastic:
                hashes('six-view', measured/'verification.json')
        else:
            step('verify-replay', '-c',
                 'import json; from capture23.verify import states, OUT; '
                 '(OUT/"states-verification.json").write_text(json.dumps(states(),indent=2)+"\\n")')

    summary = dict(mode=a.mode, layout=a.layout, deformation=elastic, seconds=timings,
                   elapsed_s=round(monotonic()-begin, 2), reference_matches=checks)
    report = out / f'run-{a.mode}-{a.layout}.json'
    report.write_text(json.dumps(summary, indent=2)+'\n')
    print(f'\nK200 · 全部请求项通过，用时 {summary["elapsed_s"]:.1f} s')
    for path in (out/'index.html' if do_free else None,
                 out/'K200.mp4' if do_free and elastic and films else None,
                 measured/'K200-six-views.mp4' if do_capture and films else None, report):
        if path:
            print(path.relative_to(ROOT))


if __name__ == '__main__':
    args = arguments()
    if not __debug__ or Path(sys.prefix).resolve() != ROOT/'.venv':
        raise SystemExit('请用 ./reproduce.sh 启动，避免使用其他 Python 环境或关闭断言。')
    (SIM/'work').mkdir(exist_ok=True)
    with (SIM/'work/run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('本仓库已有任务在运行，请使用另一份独立副本并行运行。')
        try:
            run(args)
        except subprocess.CalledProcessError as error:
            raise SystemExit(f'运行失败（退出码 {error.returncode}），请查看上方对应步骤的错误信息。')
