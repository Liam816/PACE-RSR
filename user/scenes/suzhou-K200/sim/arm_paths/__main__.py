"""Generate arm-paths.html and arm-paths.png for an existing K200 physics batch."""
import argparse
from pathlib import Path

from . import export

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('root', type=Path)
parser.add_argument('--output', type=Path, help='Default to the original rollout directory')
args = parser.parse_args()
export(args.root, args.output)
