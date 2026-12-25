"""Apply the K200 millimetre XY uniqueness check in stable slot order."""

import json
import shutil
import tempfile
from pathlib import Path

from rgbd9 import assets

from . import collect, report


def xy(row):
    pose = row["initial_pose"][:2] if "scan" in row else [row["start"][key] for key in ("x", "y")]
    return tuple(round(value * 1000) for value in pose)


def deduplicate(root, seed):
    # The original model's explicit strata are planned separately. Reserve
    # their positions first, then use a stable order across the scan workers.
    seen = {}
    order = sorted(report.SLOTS, key=lambda k: (k % 10 != 0, k))
    excluded = assets.SIM / "work" / f"{root.name}-excluded"
    for k in order:
        folder = root / f"{k:02d}"
        row = report.load(folder / "summary.json")
        location = xy(row)
        if location in seen:
            if k % 10 == 0 or (folder / "video.json").exists():
                raise ValueError(f"Nonunique frozen starts at {k} and {seen[location]}")
            excluded.mkdir(parents=True, exist_ok=True)
            # Keep the old accepted archive intact until a replacement passes.
            with tempfile.TemporaryDirectory(dir=excluded.parent) as tmp:
                stage = Path(tmp)
                (stage / "attempts").mkdir()
                journal = root / "attempts" / f"{k:02d}.jsonl"
                candidate_log = stage / "attempts" / journal.name
                shutil.copy2(journal, candidate_log)
                while location in seen:
                    lines = candidate_log.read_text().splitlines()
                    last = json.loads(lines[-1])
                    if last["attempt"] != row["attempt"] or last["failures"]:
                        raise ValueError(f"Mismatched journal {journal}")
                    last["failures"] = [f"Same millimetre XY cell as slot {seen[location]}"]
                    candidate_log.write_text("\n".join([*lines[:-1], json.dumps(last)]) + "\n")
                    candidate = stage / f"{k:02d}"
                    if candidate.exists():
                        candidate.rename(excluded / f"{k:02d}-try{row['attempt']}")
                    passed = collect.collect((stage, k, seed, 48))
                    for failure in stage.glob("rejected-*"):
                        failure.rename(root / failure.name)
                    if not passed:
                        raise RuntimeError(f"Exhausted alternate starts for {k}")
                    row = report.load(candidate / "summary.json")
                    location = xy(row)
                old = report.load(folder / "summary.json")
                folder.rename(excluded / f"{k:02d}-try{old['attempt']}")
                candidate.rename(folder)
                candidate_log.replace(journal)
                print("Distinct XY", k, location, flush=True)
        seen[location] = k
    return seen
