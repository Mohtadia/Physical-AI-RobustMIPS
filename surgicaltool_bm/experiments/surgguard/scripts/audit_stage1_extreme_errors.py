#!/usr/bin/env python3
"""Visual, visibility-aware audit of Stage-1 *evaluation matches*, no GPU inference.
Read-only source files; writes CSV and visualizations beneath SurgGuard audit folder.
"""
from pathlib import Path
import csv
import json
from collections import Counter
import cv2
import numpy as np

ROOT = Path.cwd()
DATA = ROOT / 'ablations/surgguard/stage1_fusion_all.json'
COCO = ROOT / 'dataset/cocoformat_val.json'
IMAGES = Path('/path/to/local-project/RobustMIPS')
OUT = ROOT / 'ablations/surgguard/extreme_error_audit'
OUT.mkdir(parents=True, exist_ok=True)

rows = json.loads(DATA.read_text())['rows']
annotations = {int(a['id']): a for a in json.loads(COCO.read_text())['annotations']}
records = []
for row in rows:
    ann_id = row.get('gt_annotation_id')
    if ann_id is None or row.get('gt_error_px') is None:
        continue
    ann = annotations[int(ann_id)]
    gt = np.asarray(ann['keypoints'], dtype=float).reshape(4, 3)
    pred = np.asarray(row['predicted_keypoints'], dtype=float).reshape(4, 2)
    pairs = []
    for order in [(0,1,2,3), (0,1,3,2)]:
        ref = gt[list(order)]
        errors = np.linalg.norm(pred - ref[:,:2], axis=1)
        active = ref[:,2] > 0
        if active.any():
            pairs.append((float(np.max(errors[active])), order, errors))
    if not pairs: continue
    calculated, order, errors = min(pairs, key=lambda p:p[0])
    visible = gt[:,2] == 2
    occluded = gt[:,2] == 1
    valid = gt[:,2] > 0
    worst_idx = int(np.argmax(np.where(valid[list(order)], errors, -1)))
    rec = {
        'image_id':row['image_id'], 'pose_index':row['pose_index'],
        'gt_annotation_id':int(ann_id), 'gt_box_iou':float(row['gt_box_iou']),
        'max_error_px':float(row['gt_error_px']),
        'recomputed_error_px':calculated,
        'worst_point':['entry','hinge','tip1','tip2'][worst_idx],
        'visible_gt_points':int(visible.sum()),
        'occluded_gt_points':int(occluded.sum()),
        'missing_gt_points':int((~valid).sum()),
        'pose_confidence':row['features']['pose_confidence'],
        '_order':order, '_errors':errors, '_pred':pred, '_gt':gt,
    }
    records.append(rec)
records.sort(key=lambda r:r['max_error_px'], reverse=True)

print('=== AUDIT OF MATCHED PREDICTIONS ===')
print('Total matched:',len(records))
print('>50px:',sum(r['max_error_px']>50 for r in records))
print('>100px:',sum(r['max_error_px']>100 for r in records))
for threshold in [50,100]:
    severe=[r for r in records if r['max_error_px']>threshold]
    print(f'\nERROR >{threshold}px: N={len(severe)}')
    print('Worst keypoint:',dict(Counter(r['worst_point'] for r in severe)))
    print('At least one GT occluded:',sum(r['occluded_gt_points']>0 for r in severe))
    print('Box IoU <0.5:',sum(r['gt_box_iou']<0.5 for r in severe))
    print('Box IoU >=0.75:',sum(r['gt_box_iou']>=0.75 for r in severe))
print('\nTOP 10:')
for r in records[:10]:
    print(f"{r['max_error_px']:7.1f}px | bboxIoU={r['gt_box_iou']:.3f} | "
          f"worst={r['worst_point']:5s} | occluded={r['occluded_gt_points']} | "
          f"{r['image_id']}")

cols=['image_id','pose_index','gt_annotation_id','gt_box_iou',
      'max_error_px','recomputed_error_px','worst_point',
      'visible_gt_points','occluded_gt_points','missing_gt_points','pose_confidence']
with (OUT/'all_matched_audit.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
    w.writerows({k:r[k] for k in cols} for r in records)

colors_gt=(0,210,0)  # OpenCV BGR
colors_pred=(20,30,230)
for rank,r in enumerate(records[:20],start=1):
    img=cv2.imread(str(IMAGES/r['image_id']))
    if img is None:
        print('WARNING: image missing:',r['image_id']);continue
    ann=annotations[r['gt_annotation_id']]
    x,y,w,h=map(int,ann['bbox'])
    cv2.rectangle(img,(x,y),(x+w,y+h),(0,255,255),1)
    gt=r['_gt'][list(r['_order'])]
    for k,(p,t,e) in enumerate(zip(r['_pred'],gt,r['_errors'])):
        pp=tuple(np.rint(p).astype(int))
        cv2.circle(img,pp,5,colors_pred,-1)
        cv2.putText(img,f'P{k}',(pp[0]+6,pp[1]-5),cv2.FONT_HERSHEY_SIMPLEX,.45,colors_pred,1)
        if t[2]>0:
            gg=tuple(np.rint(t[:2]).astype(int))
            cv2.circle(img,gg,5,colors_gt,2)
            cv2.line(img,pp,gg,(180,0,220),1)
            cv2.putText(img,f'G{k} v{int(t[2])} {e:.0f}px',
                        (gg[0]+5,gg[1]+12),cv2.FONT_HERSHEY_SIMPLEX,.42,colors_gt,1)
    banner=(f"rank {rank} | error {r['max_error_px']:.1f}px | "
            f"GTboxIoU {r['gt_box_iou']:.2f} | vis {r['visible_gt_points']} "
            f"occ {r['occluded_gt_points']}")
    cv2.rectangle(img,(0,0),(img.shape[1],32),(0,0,0),-1)
    cv2.putText(img,banner,(8,21),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
    cv2.imwrite(str(OUT/f'{rank:02d}_pose{r["pose_index"]}.jpg'),img)
print('\nSaved:',OUT/'all_matched_audit.csv')
print('Saved: up to 20 overlays under',OUT)
print('Image legend: red=P(prediction), green=G(GT), purple=point error, yellow=GT bbox')
print('GT v1=occluded and v2=visible; missing (v0) excluded from scoring.')
