#!/usr/bin/env python3
"""OPTIONAL MMDetection 3.x adapter for trained Mask2Former instance prediction.

IMPORTANT: mmdet pred_instances is typically already filtered/thresholded. This is
NOT equivalent to all 100 pre-NMS Mask2Former queries used in the topology paper.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True)
    p.add_argument('--split-csv',required=True)
    p.add_argument('--subset',required=True,choices=['development_validation','development_train'])
    p.add_argument('--config',required=True)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--max-frames',type=int,default=0)
    p.add_argument('--i-verified-checkpoint-did-not-train-on-this-subset',action='store_true')
    a=p.parse_args()
    if not a.i_verified_checkpoint_did_not_train_on_this_subset:
        p.error('Must explicitly verify detector did not train on this subset; training leakage invalidates feasibility results')
    try:
        from mmdet.apis import init_detector,inference_detector
    except ImportError as ex:
        raise SystemExit('MMDetection 3.x not installed in this environment. Use your detector conda env.') from ex
    root=Path(a.root);out=Path(a.out)
    with open(a.split_csv,encoding='utf-8',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r.get('subset')==a.subset]
    if a.max_frames:rows=rows[:a.max_frames]
    if not rows:raise SystemExit(f'No frames with subset {a.subset!r}')
    model=init_detector(a.config,a.checkpoint,device=a.device)
    entries=[]
    for index,r in enumerate(rows,1):
        frame=r['frame'];image=root/frame/'raw.png'
        if not image.exists():raise FileNotFoundError(image)
        sample=inference_detector(model,str(image))
        inst=sample.pred_instances
        if not hasattr(inst,'masks') or not hasattr(inst,'scores'):
            raise ValueError('Detector result lacks pred_instances.masks or scores. Is this an instance segmentation checkpoint?')
        masks=inst.masks.detach().cpu().numpy() if hasattr(inst.masks,'detach') else np.asarray(inst.masks)
        scores=inst.scores.detach().cpu().numpy() if hasattr(inst.scores,'detach') else np.asarray(inst.scores)
        h,w=Image.open(image).size[1],Image.open(image).size[0]
        if masks.ndim==2 and masks.size==0:masks=np.empty((0,h,w),dtype=np.uint8)
        if masks.ndim!=3 or masks.shape[1:]!=(h,w):
            raise ValueError(f'{frame}: predicted masks shape {masks.shape}; expected [N,{h},{w}]')
        target=out/'npz'/(frame+'.npz');target.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(target,masks=(masks>0).astype(np.uint8),scores=np.asarray(scores,dtype=np.float32))
        entries.append(dict(frame=frame,npz=str(target.resolve()),candidate_source='mmdet_pred_instances_postprocessed'))
        if index%50==0:print(f'{index}/{len(rows)} frames exported')
    out.mkdir(parents=True,exist_ok=True)
    manifest=out/'candidates.jsonl'
    manifest.write_text('\n'.join(json.dumps(x) for x in entries)+'\n')
    print(f'Saved {len(entries)} postprocessed candidate files; JSONL: {manifest}')
    print('WARNING: This adapter cannot provide all 100 raw Mask2Former queries. Do NOT compare its ceiling to the paper as if candidate pools matched.')

if __name__=='__main__':main()
