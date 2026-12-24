"""Freeze a downloaded macOS wheel set. Does not run during reproduction."""
from hashlib import file_digest
from pathlib import Path

root = Path(__file__).resolve().parents[1]
files = list((root / 'vendor/wheels/macos-arm64').glob('*.whl'))
lines = []
for requirement in (root / 'requirements.txt').read_text().splitlines():
    name, version = requirement.split('==')
    prefix = name.split('[')[0].replace('-', '_').lower() + '-' + version + '-'
    wheel, = (p for p in files if p.name.lower().startswith(prefix))
    files.remove(wheel)
    with wheel.open('rb') as f:
        sha = file_digest(f, 'sha256').hexdigest()
    lines.append(f'{requirement} --hash=sha256:{sha}')
if files:
    raise ValueError(files)
(root / 'requirements-macos-arm64.lock').write_text('\n'.join(lines) + '\n')
