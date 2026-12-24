"""Preview accepted physical trajectories while the rest of the batch runs."""

from . import report
from .cameras import install
from .collect import ROOT
from .original import OUTPUT

if __name__ == "__main__":
    install(ROOT, OUTPUT)
    dest = ROOT / "progress"
    dest.mkdir(exist_ok=True)
    folders = sorted(
        [p for p in ROOT.iterdir() if p.name.isdecimal() and (p / "summary.json").is_file()],
        key=lambda p: int(p.name),
    )
    rows = [report.load(f / "summary.json") for f in folders]
    metrics = [report.metrics(f, r) for f, r in zip(folders, rows)]
    print(report.summarize(dest, rows, metrics, final=False))
    report.arm_paths(ROOT, metrics, dest)
