"""Vendor Homebrew's FFmpeg 8.0.1 for the local macOS arm64 runtime."""
import argparse
import gzip
import hashlib
import json
import platform
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / 'vendor/runtime/ffmpeg-macos-arm64.tar.gz'
SYSTEM = ('/System/Library/', '/usr/lib/')
VERSION = '8.0.1'


def read(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.PIPE)


def imports(path):
    lines = read('otool', '-L', path).splitlines()[1:]
    # LC_ID_DYLIB is the first entry for a dylib.
    for line in lines[int(path.suffix == '.dylib'):]:
        dep = line.strip().split(' (compatibility version')[0]
        if not dep.startswith(SYSTEM):
            yield dep


def rpaths(path):
    return re.findall(r'cmd LC_RPATH\s+cmdsize \d+\s+path (.*?) \(offset', read('otool', '-l', path))


def audit(root):
    for folder in ('bin', 'lib'):
        for binary in sorted((root / folder).iterdir()):
            read('codesign', '--verify', '--strict', binary)
            if rpaths(binary):
                raise ValueError(f'Unresolved rpath in {binary}')
            for dep in imports(binary):
                prefix = '@loader_path/'
                lib = binary.parent / dep[len(prefix):]
                if not (dep.startswith(prefix) and lib.is_file() and lib.resolve().parent == root / 'lib'):
                    raise ValueError(f'Unexpected dependency {binary.name}: {dep}')
    env = {'PATH': '/usr/bin:/bin'}
    for cmd in ['ffmpeg', 'ffprobe']:
        version = subprocess.check_output([root/'bin'/cmd, '-version'], text=True, env=env).splitlines()[0]
        if version.split()[2] != VERSION:
            raise ValueError(version)
        print(version)


def pack(root):
    for folder in ('bin', 'lib', 'licenses'):
        (root / folder).mkdir(parents=True)
    queue = {}
    for tool in ('ffmpeg', 'ffprobe'):
        src = shutil.which(tool)
        if not src:
            raise FileNotFoundError(tool)
        queue[root/'bin'/tool] = Path(src).resolve(strict=True)
    manifest = {}
    seen = set()
    while queue.keys() - seen:
        dst = min(queue.keys() - seen)
        seen.add(dst)
        src = queue[dst]
        read('lipo', src, '-verify_arch', 'arm64')
        shutil.copyfile(src, dst)
        dst.chmod(0o755)
        changes = []
        if dst.suffix == '.dylib':
            changes += ['-id', '@loader_path/' + dst.name]
        for dep in imports(src):
            if not dep.startswith('/'):
                raise ValueError(f'Expected absolute Homebrew load command, got {dep}')
            dest = root/'lib'/Path(dep).name
            source = Path(dep).resolve(strict=True)
            if queue.setdefault(dest, source) != source:
                raise ValueError(f'Library collision: {dest}')
            prefix = '../lib/' if dst.parent.name == 'bin' else ''
            changes += ['-change', dep, '@loader_path/' + prefix + dest.name]
        for path in rpaths(src):
            changes += ['-delete_rpath', path]
        subprocess.run(['install_name_tool', *changes, dst], check=True)
        subprocess.run(['codesign', '--force', '--sign', '-', '--timestamp=none', dst], check=True)

        keg = src.parents[1]
        key = keg.parent.name + '-' + keg.name
        if key not in manifest:
            packages = json.loads((keg / 'sbom.spdx.json').read_text())['packages']
            package = next(p for p in packages if p['SPDXID'].startswith('SPDXRef-Archive-'))
            manifest[key] = {k: package.get(k) for k in ('name', 'versionInfo', 'downloadLocation',
                                                         'licenseConcluded', 'checksums')}
            manifest[key]['files'] = {}
            license_dir = root / 'licenses' / key
            license_dir.mkdir()
            for file in keg.iterdir():
                if file.is_file() and file.name.startswith(('COPYING', 'LICENSE', 'AUTHORS', 'NOTICE', 'PATENTS')):
                    shutil.copyfile(file, license_dir / file.name)
            if not any(license_dir.iterdir()):
                raise ValueError(f'Missing licenses: {key}')
        manifest[key]['files'][str(dst.relative_to(root))] = hashlib.sha256(src.read_bytes()).hexdigest()

    (root / 'SOURCES.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    (root / 'licenses/FFmpeg-build.txt').write_text(read(root / 'bin/ffmpeg', '-hide_banner', '-L'))
    audit(root)


def archive(root, dest):
    with dest.open('wb') as f, gzip.GzipFile(filename='', fileobj=f, mode='wb', mtime=0, compresslevel=6) as gz:
        with tarfile.open(fileobj=gz, mode='w') as out:
            for path in sorted(root.rglob('*')):
                if path.is_file():
                    info = out.gettarinfo(str(path), str(path.relative_to(root.parent)))
                    info.uid = info.gid = info.mtime = 0
                    info.uname = info.gname = ''
                    info.mode = 0o755 if path.parent.name in ('bin', 'lib') else 0o644
                    with path.open('rb') as infile:
                        out.addfile(info, infile)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    args = parser.parse_args()
    if platform.system() != 'Darwin' or platform.machine() != 'arm64':
        parser.error('Requires macOS arm64')
    out = args.output.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        root = Path(temp) / 'ffmpeg'
        pack(root)
        tmp = Path(temp) / 'runtime.tar.gz'
        archive(root, tmp)
        tmp.replace(out)
    print(hashlib.sha256(out.read_bytes()).hexdigest(), out)
