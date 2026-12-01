"""Install only onto the byte-identical R9 files listed in the overlay."""
import hashlib
import json
from pathlib import Path
import shutil
import sysconfig

root = Path(__file__).resolve().parents[1] / 'source/r10-overlay'
site = Path(sysconfig.get_paths()['purelib'])
files = json.loads((root / 'manifest.json').read_text())['files']
for row in files:
    for path, digest in [(site / row['path'], row['before_sha256']),
                         (root / 'files' / row['path'], row['sha256'])]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Unexpected source digest for {path}')
for row in files:
    shutil.copyfile(root / 'files' / row['path'], site / row['path'])
print(f'Installed {len(files)} pinned R10 runtime backports')
