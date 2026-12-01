"""Check the small source tree independently of the offline distribution."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
for folder in ['adapter', 'scripts', 'tests']:
    for path in (ROOT / folder).glob('*.py'):
        ast.parse(path.read_text(), filename=str(path))
for path in [*ROOT.glob('*.sh'), ROOT / 'scripts/common.sh']:
    subprocess.run(['bash', '-n', str(path)], check=True)
for name in ['r8-pr66497', 'r8-hf2', 'r9-overlay', 'r10-overlay']:
    folder = ROOT / 'source' / name
    for row in json.loads((folder / 'manifest.json').read_text())['files']:
        digest = hashlib.sha256((folder / 'files' / row['path']).read_bytes()).hexdigest()
        if digest != row['sha256']:
            raise ValueError(f"{name}: {row['path']} differs from overlay manifest")
print('Source syntax and sealed overlays match.')
