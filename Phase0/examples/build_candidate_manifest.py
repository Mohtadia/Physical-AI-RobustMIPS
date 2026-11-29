#!/usr/bin/env python3
"""Generate candidate JSONL from NPZ files laid out in the same relative hierarchy as dataset."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--data',required=True,help='Original hierarchical dataset root')
p.add_argument('--npz-root',required=True,help='Root containing NPZ at FRAME_RELATIVE_PATH.npz')
p.add_argument('--out',required=True)
a=p.parse_args()
root=Path(a.data);preds=Path(a.npz_root);result=[]
for ann in sorted(root.rglob('raw.json')):
    frame=ann.parent.relative_to(root).as_posix()
    if frame.split('/')[0] not in ('training','val','testing'):continue
    target=preds/(frame+'.npz')
    if target.exists():result.append(dict(frame=frame,npz=str(target.resolve())))
out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
out.write_text('\n'.join(json.dumps(r) for r in result)+'\n')
print(f'Wrote {len(result)} predictions to {out}')
