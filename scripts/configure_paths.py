"""Create a private copy with historical path placeholders replaced.

This adjusts paths only; it does not validate dependencies or datasets.
"""
import argparse
from pathlib import Path
import shutil

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--project-root', required=True, help='Root preserving the historical source-project layout')
p.add_argument('--home-root', required=True, help='Local home prefix containing any referenced environment paths')
p.add_argument('--output', required=True, help='New private directory; must not already exist')
a = p.parse_args()
source = Path(__file__).resolve().parents[1]
target = Path(a.output).resolve()
if target.exists() or target == source or source in target.parents:
    raise SystemExit('Output must be a new directory outside the release tree')
shutil.copytree(source, target, ignore=shutil.ignore_patterns('.git', '__pycache__', '.pytest_cache'))
changed = 0
for f in target.rglob('*'):
    if f.is_file() and f.suffix in {'.py', '.md', '.txt', '.yml'}:
        old = f.read_text(encoding='utf8')
        new = old.replace('/path/to/local-project', a.project_root.rstrip('/')).replace('/path/to/local-home', a.home_root.rstrip('/'))
        if new != old:
            f.write_text(new, encoding='utf8')
            changed += 1
print(f'Configured {changed} files in {target}; verify paths and dependencies before use.')
