#!/usr/bin/env python3
"""Create synthetic data to prove the Phase0 CLI runs. Not surgical study data."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw

root=Path(__file__).resolve().parent/'synthetic_robust_mips'
croot=Path(__file__).resolve().parent/'synthetic_predictions'
croot.mkdir(exist_ok=True)
manifest=[]
for proc_num,proc in enumerate(['Proc01','Proc02','Proc03','Proc04']):
 for f in range(3):
    folder=root/'training'/'rectal_resection'/proc/f'frame_{f:04d}'
    folder.mkdir(parents=True,exist_ok=True)
    im=Image.new('RGB',(128,96),(32,26,40));draw=ImageDraw.Draw(im)
    label=np.zeros((96,128),dtype=np.uint8)
    poses=[]
    n=0 if f==2 and proc_num==0 else 2
    masks=[];scores=[]
    for idx in range(n):
        x=10+idx*57+proc_num*2+f
        y=20+idx*10+(f%2)*7
        label[y:y+40,x:x+13]=idx+1
        draw.rectangle((x,y,x+12,y+39),fill=(135+idx*40,145,180))
        # entry can be outside/at boundary, excluded from comparison
        pts=[[x+6,0],[x+6,y+20],[x+6,y+30],None]
        poses.append({'nodes':pts,'tags':['occluded','visible','visible','missing'],
                      'edges':[[0,1],[1,2]],'transitions':[]})
        good=(label==(idx+1))
        masks.append(good.copy());scores.append(0.76-idx*0.03)
        duplicate=np.zeros_like(good);duplicate[y:y+38,x+1:x+12]=1
        masks.append(duplicate);scores.append(0.60)
    fake=np.zeros_like(label,dtype=bool);fake[72:85,0:28]=True
    masks.append(fake);scores.append(0.95)  # high-scoring false positive
    Image.fromarray(label).save(folder/'instrument_instances.png')
    im.save(folder/'raw.png')
    (folder/'raw.json').write_text(json.dumps(poses,indent=2))
    relative=folder.relative_to(root).as_posix()
    predfile=croot/(relative.replace('/','__')+'.npz')
    np.savez_compressed(predfile,masks=np.asarray(masks,dtype=np.uint8),scores=np.asarray(scores,dtype=np.float32))
    manifest.append({'frame':relative,'npz':predfile.name})
(croot/'candidates.jsonl').write_text('\n'.join(json.dumps(x) for x in manifest)+'\n')
print('Synthetic dataset:',root)
print('Candidate manifest:',croot/'candidates.jsonl')
