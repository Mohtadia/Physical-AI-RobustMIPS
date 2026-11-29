#!/usr/bin/env python3
"""Phase 0 pilot for ROBUST-MIPS: annotation audit, safe splits and mask-candidate oracle.

Never interpret the pose-to-mask proximity inferred here as official instance-ID correspondence.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


def dump(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def csv_write(rows, path, fields=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    fields = fields or (list(rows[0]) if rows else [])
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader(); w.writerows(rows)


def _clean_name(value):
    """Only for cross-file lookup, not a claim of patient equivalence."""
    return re.sub(r'[^a-z0-9]', '', str(value).lower())


def parse_flat_name(filename):
    """Parse flattened ROBUST-MIPS names while preserving stage and procedure.

    Supports both:
      Training__Proctocolectomy__10__100500.png
      Testing__Stage_1__Proctocolectomy__1__123456.png
      Testing__Stage_2__Proctocolectomy__1__123456.png
      Testing__Stage_3__Sigmoid__1__123456.png
      Testing_stage3__Sigmoid__1__123456.png (legacy alias)

    The original stage is part of the basename for testing frames, even for
    the COCO file called cocoformat_val.json. Stage 1 is not patient-independent.
    """
    name=Path(filename).stem
    fields=name.split('__')
    if len(fields)<4 or not fields[-1] or not fields[-2]:
        raise ValueError('Unknown flattened image name: '+name)

    prefix=fields[0].lower()
    start=1
    if prefix=='training':
        stage='training'
    elif prefix in ('val','validation'):
        stage='stage1'
    elif prefix=='testing':
        if len(fields)<5:
            raise ValueError('Testing filename missing stage: '+name)
        match=re.fullmatch(r'stage[_-]?([123])',fields[1],flags=re.IGNORECASE)
        if match is None:
            raise ValueError('Testing filename has unknown stage: '+name)
        stage='stage'+match.group(1)
        start=2
    else:
        match=re.fullmatch(r'testing[_-]?stage[_-]?([123])',prefix)
        if match is None:
            raise ValueError('Unknown ROBUST-MIPS phase prefix: '+name)
        stage='stage'+match.group(1)

    surgery='__'.join(fields[start:-2])
    if not surgery:raise ValueError('Missing surgery name: '+name)
    return dict(stage=stage,surgery=surgery,procedure_id=fields[-2],frame_id=fields[-1])


def masks_index(masks_root):
    """Locate original masks by preserved surgery/procedure/frame paths.

    Original records: ROOT/Training/Surgery/Procedure/Frame/instrument_instances.png
              or ROOT/Testing/Stage_2/Surgery/Procedure/Frame/instrument_instances.png
    Any duplicate key fails rather than silently matching the wrong case.
    """
    found={}
    if not masks_root: return found
    root=Path(masks_root)
    if not root.is_dir(): raise FileNotFoundError('Masks root does not exist: '+str(root))
    for mask in root.rglob('instrument_instances.png'):
        components=mask.relative_to(root).parts[:-1]
        lower=[part.lower() for part in components]
        if len(components)<4:continue
        if 'training' in lower:
            st='training'
        elif 'stage_1' in lower or 'stage1' in lower:
            st='stage1'
        elif 'stage_2' in lower or 'stage2' in lower:
            st='stage2'
        elif 'stage_3' in lower or 'stage3' in lower:
            st='stage3'
        else:continue
        sur,proc,frame=components[-3:]
        key=(st,_clean_name(sur),_clean_name(proc),_clean_name(frame))
        if key in found:raise ValueError(f'Duplicate original mask key {key}: {found[key]} and {mask}')
        found[key]=mask
    if not found:
        raise ValueError('No original instrument_instances.png masks found under: '+str(root))
    return found


def discover(root, masks_root=None):
    root = Path(root)
    if not root.is_dir(): raise FileNotFoundError('Dataset root does not exist: '+str(root))
    records = []
    original=list(root.rglob('raw.json'))
    if original:
        for ann in sorted(original):
            folder = ann.parent
            parts = folder.relative_to(root).parts
            if len(parts) < 4 or parts[0].lower() not in ('training', 'val', 'testing'):
                continue
            records.append(dict(frame=folder.relative_to(root).as_posix(), split=parts[0],
                                surgery=parts[1], procedure='/'.join(parts[1:-1]),
                                annotation=ann, mask=folder / 'instrument_instances.png',
                                image=folder / 'raw.png'))
        if records:return records

    # Public MMPose training layout includes flattened images and COCO JSONs.
    index=masks_index(masks_root)
    errors=[]
    for split,co_name in [('training','cocoformat_train.json'),
                          ('val','cocoformat_val.json'),('testing','cocoformat_test.json')]:
        cp=root/co_name
        if not cp.exists():continue
        coco=json.loads(cp.read_text(encoding='utf-8'))
        if not isinstance(coco,dict) or not isinstance(coco.get('images'),list):
            raise ValueError(f'Bad COCO images list in {cp}')
        anno_by_image=defaultdict(list)
        for ann in coco.get('annotations',[]):
            anno_by_image[ann.get('image_id')].append(ann)
        for item in coco['images']:
            basename=Path(item.get('file_name','')).name
            try: pieces=parse_flat_name(basename)
            except ValueError as exc:
                errors.append(str(exc));continue
            expected_stage={'training':'training','val':'stage1','testing':None}[split]
            if expected_stage and pieces['stage'] != expected_stage:
                raise ValueError(f'Inconsistent split in COCO file {cp}: {basename}')
            if split=='testing' and pieces['stage'] not in ('stage2','stage3'):
                raise ValueError('Expected stage2 or stage3 in testing basename: '+basename)
            image=root/split/'img'/basename
            jp=root/split/'json'/(Path(basename).stem+'.json')
            key=(pieces['stage'],_clean_name(pieces['surgery']),
                 _clean_name(pieces['procedure_id']),_clean_name(pieces['frame_id']))
            mask=index.get(key)
            # Auto-detect separately stored instance masks when present.
            if mask is None:
                for folder in ('masks','mask','instances','segmentation'):
                    possible=root/split/folder/basename
                    if possible.exists():mask=possible;break
            if mask is None:mask=root/split/'masks'/basename
            record={'frame':(Path(split)/'img'/basename).as_posix(),
                    'split':split, 'stage':pieces['stage'], 'surgery':pieces['surgery'],
                    'procedure':pieces['surgery']+'/'+pieces['procedure_id'],
                    'procedure_id':pieces['procedure_id'], 'frame_id':pieces['frame_id'],
                    'annotation':jp if jp.exists() else None,
                    'coco_anns':anno_by_image.get(item.get('id'),[]),
                    'mask':mask,'image':image}
            records.append(record)
    if errors:
        raise ValueError('Unrecognized image basenames (up to 5): '+str(errors[:5]))
    if not records:
        raise ValueError('No original hierarchical raw.json or flat COCO records found. '
                         'Expected ROOT/cocoformat_train.json + ROOT/training/img/*.png')
    keys=[r['frame'] for r in records]
    if len(keys)!=len(set(keys)):
        raise ValueError('Duplicate frame identifiers found in COCO images list')
    return sorted(records,key=lambda r:r['frame'])


def record_poses(r):
    """Use source per-image annotation if present; otherwise fall back to COCO.

    COCO converter creates one synthetic empty annotation (num_keypoints=0,
    bbox=[0,0,0,0]) for each empty frame. This is NOT a real instrument.
    """
    if r.get('annotation') is not None and Path(r['annotation']).exists():
        return get_poses(r['annotation'])
    if 'coco_anns' not in r:
        raise FileNotFoundError('No usable pose annotation for '+r['frame'])
    poses=[]
    for ann in r['coco_anns']:
        coords=ann.get('keypoints') or []
        if len(coords)!=12:
            raise ValueError(f'{r["frame"]}: expected 12 COCO keypoint values, got {len(coords)}')
        bbox=ann.get('bbox',[0,0,0,0])
        if not any(float(x) for x in coords) and not any(float(x) for x in bbox) and int(ann.get('num_keypoints',0))==0:
            continue  # artificial empty-frame COCO placeholder
        points=[];tags=[]
        for j in range(4):
            x,y,v=coords[3*j:3*j+3];v=int(v)
            if v not in (0,1,2):raise ValueError(f'{r["frame"]}: bad visibility {v}')
            points.append((float(x),float(y)) if v else None)
            tags.append({0:'missing',1:'occluded',2:'visible'}[v])
        poses.append(dict(points=points,tags=tags,index=len(poses)))
    return poses


def get_poses(path):
    obj = json.loads(Path(path).read_text(encoding='utf-8'))
    if isinstance(obj, dict):
        # Some transformations wrap the original annotation list in a named key.
        for k in ('annotations', 'instruments', 'poses'):
            if k in obj and isinstance(obj[k], list): obj = obj[k]; break
    if not isinstance(obj, list):
        raise ValueError(f'{path}: expected list of instrument dictionaries, got {type(obj).__name__}')
    result = []
    for idx, p in enumerate(obj):
        if not isinstance(p, dict): raise ValueError(f'{path}: pose {idx} not a dictionary')
        nodes, tags = p.get('nodes'), p.get('tags')
        if nodes is None or tags is None:
            raise ValueError(f'{path}: pose {idx} missing nodes/tags')
        if len(nodes) != 4 or len(tags) != 4:
            raise ValueError(f'{path}: pose {idx} expected four nodes/tags, got {len(nodes)}/{len(tags)}')
        points=[]
        for x in nodes:
            if x is None: points.append(None)
            elif isinstance(x, (list, tuple)) and len(x)>=2:
                points.append((float(x[0]), float(x[1])))
            else: raise ValueError(f'{path}: unrecognized keypoint: {x!r}')
        result.append(dict(points=points, tags=[str(t).lower() for t in tags], index=idx))
    return result


def read_labelmap(path):
    path=Path(path)
    if not path.exists(): raise FileNotFoundError(f'Missing GT mask: {path}')
    im = Image.open(path)
    arr = np.asarray(im)
    if arr.ndim == 2:
        return arr.astype(np.int64), str(im.mode)
    if arr.ndim == 3 and arr.shape[-1] in (3,4):
        rgb=arr[:,:,:3].astype(np.int64)
        if np.array_equal(rgb[:,:,0],rgb[:,:,1]) and np.array_equal(rgb[:,:,1],rgb[:,:,2]):
            return rgb[:,:,0], str(im.mode)
        return ((rgb[:,:,0]<<16)|(rgb[:,:,1]<<8)|rgb[:,:,2]), str(im.mode)
    raise ValueError(f'Unexpected mask shape {arr.shape}, mode={im.mode}: {path}')


def masks_from_label(labelmap):
    vals,counts = np.unique(labelmap,return_counts=True)
    ids=[int(v) for v,c in zip(vals,counts) if int(v)!=0 and int(c)>0]
    return ids,[labelmap==v for v in ids]


def support_score(mask, pose, tol=5, outside=None):
    """Visible hinge/tip support; exclude image/FOV entry point by design.

    Returns (score, number of usable visible points). This is a heuristic proxy,
    not an identity label and not a physical-validity metric.
    """
    h,w=mask.shape
    pts=[]
    for j in (1,2,3):
        point=pose['points'][j]
        if point is not None and pose['tags'][j] == 'visible':
            x,y=point
            if 0<=x<w and 0<=y<h: pts.append((x,y))
    if not pts: return 0.,0
    # Allow near-boundary points; robust to 1-5 px annotation offsets.
    if outside is None:outside=distance_transform_edt(~mask)
    weights=[]
    for x,y in pts:
        d=outside[min(int(round(y)),h-1),min(int(round(x)),w-1)]
        weights.append(max(0.,1.-float(d)/(tol+1.e-8)))
    return float(np.mean(weights)),len(pts)


def compat_matrix(gt_masks, poses, tol=5):
    matrix=np.zeros((len(gt_masks),len(poses)),dtype=float)
    points=np.zeros_like(matrix,dtype=int)
    for i,m in enumerate(gt_masks):
        outside=distance_transform_edt(~m)
        for j,p in enumerate(poses):
            s,n=support_score(m,p,tol=tol,outside=outside)
            matrix[i,j]=s;points[i,j]=n
    return matrix,points


def best_pairs(matrix, min_score=0):
    if not matrix.size: return []
    # Linear assignment maximizes summed geometric support but does NOT certify identity.
    row,col=linear_sum_assignment(matrix,maximize=True)
    return [(int(i),int(j),float(matrix[i,j])) for i,j in zip(row,col) if matrix[i,j]>=min_score]


def cmd_pose_audit(args):
    """Audit COCO or per-frame keypoints even without segmentation masks."""
    records=discover(args.root,args.masks_root)
    records=[r for r in records if r['split']==args.split]
    if args.max_frames:records=records[:args.max_frames]
    rows=[]; errors=[]; visibility=Counter(); reviewed=0
    out=Path(args.out)
    for r in records:
        try:
            poses=record_poses(r)
            if not r['image'].is_file():raise FileNotFoundError('Missing image: '+str(r['image']))
            with Image.open(r['image']) as source:
                width,height=source.size
            flags=[]; out_of_bounds=0
            for pose in poses:
                for p,t in zip(pose['points'],pose['tags']):
                    visibility[t]+=1
                    if p is not None and not (0<=p[0]<width and 0<=p[1]<height):out_of_bounds+=1
            if out_of_bounds:flags.append('OUT_OF_BOUNDS_ANNOTATED_POINTS')
            if any(len(p['points'])!=4 for p in poses):flags.append('BAD_KEYPOINT_COUNT')
            rows.append(dict(frame=r['frame'],split=r['split'],stage=r.get('stage',r['split']),
                             procedure=r['procedure'],n_poses=len(poses),
                             visible=sum(t=='visible' for p in poses for t in p['tags']),
                             occluded=sum(t=='occluded' for p in poses for t in p['tags']),
                             missing=sum(t=='missing' for p in poses for t in p['tags']),
                             masks_present=r['mask'].is_file(), flags=';'.join(flags)))
            if reviewed<args.visual_limit and poses:
                im=Image.open(r['image']).convert('RGB');draw=ImageDraw.Draw(im)
                colors=['red','lime','yellow','cyan']
                for n,p in enumerate(poses):
                    for j,xy in enumerate(p['points']):
                        if xy is None:continue
                        x,y=xy
                        if 0<=x<width and 0<=y<height:
                            draw.ellipse((x-4,y-4,x+4,y+4),outline=colors[j],width=2)
                            draw.text((x+5,y),f'P{n}:{j}',fill=colors[j])
                (out/'pose_visuals').mkdir(parents=True,exist_ok=True)
                im.save(out/'pose_visuals'/(Path(r['frame']).stem+'.jpg'))
                reviewed+=1
        except Exception as exc:
            errors.append({'frame':r['frame'],'error':str(exc)})
    csv_write(rows,out/'pose_frames.csv',fields=['frame','split','stage','procedure','n_poses',
                 'visible','occluded','missing','masks_present','flags'])
    summary=dict(frames_requested=len(records),frames_evaluated=len(rows),
                 procedures=len({r['procedure'] for r in rows}),
                 poses=sum(r['n_poses'] for r in rows),
                 empty_pose_frames=sum(r['n_poses']==0 for r in rows),
                 masks_present=sum(r['masks_present'] for r in rows),
                 visibility=dict(visibility),
                 flagged_frames=sum(bool(r['flags']) for r in rows),
                 errors=errors[:50],
                 important='Pose labels can be audited without masks. Correct pose-mask identity mapping and segmentation oracle require instrument_instances.png.')
    dump(summary,out/'summary.json')
    print(json.dumps(summary,indent=2))


def cmd_inventory(args):
    records=discover(args.root,args.masks_root); by_split=Counter(r['split'] for r in records)
    groups={s:sorted({r['procedure'] for r in records if r['split']==s}) for s in by_split}
    mask_found=sum(r['mask'].is_file() for r in records)
    img_found=sum(r['image'].is_file() for r in records)
    data={'frames':len(records),'by_split':dict(by_split),
          'images_present':img_found,'instance_masks_present':mask_found,
          'instance_masks_missing':len(records)-mask_found,
          'procedures_by_split':{s:len(v) for s,v in groups.items()},
          'procedure_names_by_split':groups,
          'overlap_of_procedure_names':{f'{a}_vs_{b}':sorted(set(groups[a])&set(groups[b]))
                     for a in groups for b in groups if a<b},
          'note':'Procedure names alone do not prove patient-disjointness; verify original metadata.'}
    dump(data,Path(args.out)/'inventory.json')
    print(json.dumps({k:v for k,v in data.items() if k!='procedure_names_by_split'},indent=2))


def cmd_split(args):
    records=discover(args.root,args.masks_root)
    dev=[r for r in records if r['split'].lower()=='training']
    if not dev: raise ValueError('Expected original training split')
    by_surg=defaultdict(list)
    for r in dev: by_surg[r['surgery']].append(r['procedure'])
    rng=random.Random(args.seed); valid=set(); allgroups=sorted(set(r['procedure'] for r in dev))
    if len(allgroups)<3: raise ValueError('Need >=3 training procedures to carve out internal validation')
    for surg,procs in sorted(by_surg.items()):
        group=sorted(set(procs));rng.shuffle(group)
        if len(group)>=2: valid.update(group[:max(1,int(round(len(group)*args.val_fraction)))])
    if not valid: valid.add(allgroups[-1])
    train=set(allgroups)-valid
    if not train: raise ValueError('No development training procedures left')
    train_list=sorted(train);rng.shuffle(train_list)
    if args.folds>len(train_list):
        raise ValueError(f'Cannot have {args.folds} folds with just {len(train_list)} development train procedures')
    foldmap={proc:j%args.folds for j,proc in enumerate(train_list)}
    rows=[]
    for r in records:
        subset = ('development_validation' if r['procedure'] in valid else 'development_train') if r['split']=='training' else ('official_stage1_not_independent' if r['split']=='val' else 'official_test_'+r['stage'])
        rows.append(dict(frame=r['frame'],original_split=r['split'],stage=r.get('stage',r['split']),surgery=r['surgery'],
                         procedure=r['procedure'],subset=subset,
                         crossfit_fold=foldmap.get(r['procedure'],'') if subset=='development_train' else ''))
    csv_write(rows,args.out)
    summary={'development_train_procedures':len(train),'development_validation_procedures':len(valid),
             'folds':args.folds,'frames_by_subset':dict(Counter(r['subset'] for r in rows)),
             'warning':'Cross-fitting fold assignments are a plan, not generated out-of-fold predictions. '
                       'Train each upstream model excluding the designated fold. Stage1 is not patient-independent.'}
    dump(summary,Path(args.out).with_suffix('.summary.json'))
    print(json.dumps(summary,indent=2))


def maybe_visual(r, poses, ids, maskmap, pairs, flagged, out, limit, count):
    if not flagged or count>=limit or not r['image'].exists(): return count
    try: im=Image.open(r['image']).convert('RGB')
    except Exception: return count
    colors=['#00ff99','#ffcc00','#ff5588','#55bbff','#ee77ff']
    # Overlay source pixel-ID masks to support manual alignment inspection.
    rgb=np.asarray(im).copy()
    palette=[(0,255,153),(255,204,0),(255,85,136),(85,187,255),(238,119,255)]
    for i,value in enumerate(ids):
        region=(maskmap==value)
        rgb[region]=(0.68*rgb[region]+0.32*np.array(palette[i%len(palette)])).astype('uint8')
    im=Image.fromarray(rgb);draw=ImageDraw.Draw(im)
    matched={pj:mi for mi,pj,_ in pairs}
    for i,value in enumerate(ids):
        draw.text((max(10,im.width-160),10+i*17),f'Mask pixel ID {value}', fill=colors[i%len(colors)])
    for j,p in enumerate(poses):
        c=colors[j%len(colors)]
        for k in (1,2,3):
            xy=p['points'][k]
            if xy is None:continue
            x,y=xy
            if not (0<=x<im.width and 0<=y<im.height):continue
            rad=6
            draw.ellipse((x-rad,y-rad,x+rad,y+rad),outline=c,width=2)
            draw.text((x+7,y+3),f'P{j}:{["entry","hinge","tip1","tip2"][k]}',fill=c)
        draw.text((10,10+17*j),f'Pose {j}-> maskID {ids[matched[j]] if j in matched else "?"}',fill=c)
    out.mkdir(parents=True,exist_ok=True)
    safe=r['frame'].replace('/','__')
    im.save(out/f'{safe}.jpg',quality=92)
    return count+1


def cmd_audit(args):
    records=discover(args.root,args.masks_root)
    if args.split:records=[r for r in records if r['split']==args.split]
    if args.max_frames:records=records[:args.max_frames]
    missing=[r for r in records if not r['mask'].is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} of {len(records)} selected frames have no instance masks. '
            'The converted MMPose download provides keypoints, but an instance-mask audit '
            'requires the original ROBUST-MIPS instrument_instances.png files. '
            'Use pose-audit now; for mask-audit pass --masks-root /path/to/original/RobustMIPS. '
            'Example missing: '+str(missing[0]['mask']))
    out=Path(args.out);rows=[];per_pose=[];viscount=0
    errors=[]
    for r in records:
        try:
            poses=record_poses(r);labels,mode=read_labelmap(r['mask'])
            ids,gmasks=masks_from_label(labels)
            matrix,visible=compat_matrix(gmasks,poses,tol=args.tolerance)
            pairs=best_pairs(matrix,min_score=-1)
            matched={j:(i,score) for i,j,score in pairs}
            n_wrong=0;flag=[]
            if len(ids)!=len(poses):flag.append('COUNT_MISMATCH')
            if len(ids)!=len(set(ids)):flag.append('MASK_COLOR_ISSUE')
            if len(poses)>0 and len(ids)==1 and int(ids[0]) in (1,255) and len(poses)>1:
                flag.append('POSSIBLE_BINARY_SEMANTIC_MASK')
            for j,p in enumerate(poses):
                m_i,s=matched.get(j,(-1,0.))
                viable=int(visible[:,j].max()) if len(ids) else 0
                ambiguous=False
                if not viable:flag.append('POSE_HAS_NO_VISIBLE_HINGE_OR_TIPS')
                elif s < args.min_support:flag.append('LOW_KEYPOINT_SUPPORT');n_wrong+=1
                elif len(ids)>1:
                    order=sorted(matrix[:,j],reverse=True)
                    ambiguous=(order[0]-order[1] < args.min_margin)
                    if ambiguous:flag.append('AMBIGUOUS_ASSOCIATION')
                per_pose.append(dict(frame=r['frame'],procedure=r['procedure'],pose_index=j,
                                     inferred_mask_value=ids[m_i] if m_i>=0 else '',
                                     matched_support=round(float(s),5),usable_points=viable,
                                     needs_manual_review=bool(not viable or s<args.min_support or ambiguous)))
            flag=sorted(set(flag))
            rows.append(dict(frame=r['frame'],split=r['split'],procedure=r['procedure'],
                             gt_mask_count=len(ids),gt_pose_count=len(poses),png_mode=mode,
                             mask_values=';'.join(map(str,ids)),flags=';'.join(flag),
                             matched_pose_count=len(pairs),weak_pose_count=n_wrong))
            viscount=maybe_visual(r,poses,ids,labels,pairs,bool(flag),out/'manual_review',args.visual_limit,viscount)
        except Exception as exc:
            errors.append({'frame':r['frame'],'error':str(exc)})
            rows.append(dict(frame=r['frame'],split=r['split'],procedure=r['procedure'],flags='READ_ERROR'))
    csv_write(rows,out/'frames.csv',fields=['frame','split','procedure','gt_mask_count','gt_pose_count','png_mode','mask_values','flags','matched_pose_count','weak_pose_count'])
    csv_write(per_pose,out/'pose_mask_suggestions.csv',fields=['frame','procedure','pose_index','inferred_mask_value','matched_support','usable_points','needs_manual_review'])
    summary={'frames_checked':len(rows),'frames_flagged':sum(bool(r['flags']) for r in rows),
             'poses_checked':len(per_pose),'poses_weak_or_ambiguous':sum(p['needs_manual_review'] for p in per_pose),
             'flag_types':dict(Counter(tag for r in rows for tag in r['flags'].split(';') if tag)),
             'read_errors':errors[:50],
             'IMPORTANT':'Geometric matching is a hypothesis, never proof that pose IDs equal mask pixel values. '
                        'Review overlays and source metadata before using associations as training labels.'}
    dump(summary,out/'summary.json');print(json.dumps(summary,indent=2))


def load_candidates(path, root, frame, threshold=0.5):
    path=Path(path)
    if not path.is_absolute():path=Path(root)/path
    if not path.exists():raise FileNotFoundError(f'{frame}: candidates missing {path}')
    with np.load(path,allow_pickle=False) as z:
        if 'masks' not in z:raise ValueError(f'{path}: npz needs masks array')
        masks=np.asarray(z['masks']);scores=np.asarray(z['scores'],dtype=float) if 'scores' in z else np.ones(masks.shape[0])
    if masks.ndim!=3 or len(scores)!=len(masks):
        raise ValueError(f'{path}: masks must be [N,H,W] and scores [N]')
    if masks.dtype.kind=='f':
        if not (float(masks.min())>=0 and float(masks.max())<=1):
            raise ValueError(f'{path}: float masks expected probabilities [0,1], not logits')
        masks=(masks>=threshold)
    else:masks=(masks>0)
    valid=np.any(masks,axis=(1,2))
    return masks[valid],scores[valid]


def iou_matrix(candidates, gt_masks):
    a=np.zeros((len(candidates),len(gt_masks)),float)
    if not len(candidates) or not len(gt_masks):return a
    garea=[int(x.sum()) for x in gt_masks]
    for i,mask in enumerate(candidates):
        area=int(mask.sum())
        for j,ref in enumerate(gt_masks):
            inter=int(np.count_nonzero(mask & ref))
            union=area+garea[j]-inter
            a[i,j]=inter/union if union else 0
    return a


def max_matches(iou, threshold=0.5):
    if not iou.size:return 0
    edges=csr_matrix(iou>=threshold)
    # NOTE sparse matrices containing false zeros are eliminated.
    edges.eliminate_zeros()
    result=maximum_bipartite_matching(edges,perm_type='row')
    return int(np.count_nonzero(result!=-1))


def f1_for_subset(iou, chosen, n_gt, threshold=0.5):
    if n_gt<=0:return None
    selected=iou[list(chosen),:] if len(chosen) else np.zeros((0,n_gt))
    matched=max_matches(selected,threshold)
    return 2*matched/(n_gt+len(chosen)) if n_gt+len(chosen) else None


def greedy_select(candidates, scores, k, overlap_penalty=0.6):
    """Lightweight fixed-count overlap-aware comparator; NOT the topology paper model."""
    k=min(k,len(candidates)); chosen=[]
    for _ in range(k):
        best=(-float('inf'),-1)
        for i in range(len(candidates)):
            if i in chosen:continue
            overlaps=[]
            for j in chosen:
                union=np.count_nonzero(candidates[i]|candidates[j]);inter=np.count_nonzero(candidates[i]&candidates[j])
                overlaps.append(inter/union if union else 0.)
            value=float(scores[i])-overlap_penalty*(max(overlaps) if overlaps else 0.)
            if value>best[0]:best=(value,i)
        chosen.append(best[1])
    return chosen


def pose_select(candidates,scores,poses,k,tolerance=5):
    """Oracle-GT pose assignment probe; uses pose coords and true k, no GT mask matching.

    Does not learn, and should not be presented as the proposed final method.
    """
    n=len(candidates); k=min(k,n)
    if k==0:return []
    scores=np.asarray(scores,dtype=float)
    if not len(poses):return list(np.argsort(-scores)[:k])
    comp,_=compat_matrix(candidates,poses,tol=tolerance)
    # Small prespecified score tie breaker. Zero-support poses confer no advantage.
    sc=np.clip(scores,0.,1.)
    utility=comp+0.05*sc[:,None]*(comp>0)
    rr,cc=linear_sum_assignment(utility,maximize=True)
    matched=sorted(((float(utility[i,j]),int(i)) for i,j in zip(rr,cc) if utility[i,j]>0),reverse=True)
    chosen=[]
    for _,i in matched:
        if i not in chosen and len(chosen)<k:chosen.append(i)
    for i in np.argsort(-scores):
        if len(chosen)==k:break
        if int(i) not in chosen:chosen.append(int(i))
    return chosen


def per_case_means(rows, keys):
    grouped=defaultdict(list)
    for r in rows:grouped[r['procedure']].append(r)
    return {case:{k:float(np.mean([x[k] for x in items if x.get(k) is not None]))
                          for k in keys if any(x.get(k) is not None for x in items)} for case,items in grouped.items()}


def bootstrap_diff(cases,a,b,seed=42,nboots=2000):
    differences=np.asarray([c[a]-c[b] for c in cases.values() if a in c and b in c],dtype=float)
    if not len(differences):return None
    result={'n_procedures':len(differences),'delta_mean':float(np.mean(differences))}
    if len(differences)<2:return dict(**result,ci95=None,note='At least 2 procedures needed for bootstrap interval')
    rng=np.random.default_rng(seed)
    draws=rng.choice(differences,(nboots,len(differences)),replace=True).mean(axis=1)
    result['ci95']=[float(x) for x in np.quantile(draws,[0.025,0.975])]
    return result


def random_other_frame_pose(current, all_pose, procedure_lookup, rng):
    # Same-count, DIFFERENT-procedure null. Swapping order is not a valid null.
    opts=[p for frame,p in all_pose.items() if frame!=current
          and procedure_lookup[frame]!=procedure_lookup[current]
          and len(p)==len(all_pose[current])]
    if not opts:return None
    return opts[int(rng.integers(0,len(opts)))]


def cmd_oracle(args):
    root=Path(args.root);out=Path(args.out)
    records={r['frame']:r for r in discover(root,args.masks_root)}
    if args.manifest:
        with open(args.manifest, newline='', encoding='utf-8') as f:
            selected={r['frame'] for r in csv.DictReader(f) if r.get('subset')==args.subset}
        records={k:v for k,v in records.items() if k in selected}
    manifest={}
    for line in Path(args.candidates).read_text().splitlines():
        if not line.strip():continue
        obj=json.loads(line)
        if obj['frame'] in manifest:raise ValueError('Duplicate candidate frame: '+obj['frame'])
        manifest[obj['frame']]=obj['npz']
    selected=[r for frame,r in records.items() if frame in manifest]
    if args.max_frames:selected=selected[:args.max_frames]
    if not selected:raise ValueError('No frames overlap candidate manifest and selected dataset frames')
    missing=[r for r in selected if not r['mask'].is_file()]
    if missing:raise FileNotFoundError('Oracle requires instance masks. Provide --masks-root ORIGINAL_DATASET_ROOT; first missing: '+str(missing[0]['mask']))
    rng=np.random.default_rng(args.seed)
    poses_by_frame={r['frame']:record_poses(r) for r in selected}
    procedure_lookup={r['frame']:r['procedure'] for r in selected}
    output=[];errors=[]
    for r in selected:
        try:
            pose=poses_by_frame[r['frame']];labels,_=read_labelmap(r['mask']);ids,gt=masks_from_label(labels)
            cand,score=load_candidates(manifest[r['frame']],Path(args.candidates).parent,r['frame'],args.threshold)
            if len(cand) and cand.shape[1:]!=labels.shape:
                raise ValueError('Candidate masks have shape '+str(cand.shape[1:])+'; GT shape '+str(labels.shape)+'. Align masks BEFORE export; do not silently resize.')
            ni=len(cand);g=len(gt);mat=iou_matrix(cand,gt)
            m=max_matches(mat,args.iou)
            if g==0:
                output.append(dict(frame=r['frame'],procedure=r['procedure'],g=0,n=ni,covered=0,
                                   oracle_free=None,oracle_fixed=None,topk_fixed=None,greedy_fixed=None,
                                   pose_gt=None,pose_wrong_frame=None,positive=False))
                continue
            fixed=min(g,ni)
            top=list(np.argsort(-score)[:fixed]);greedy=greedy_select(cand,score,fixed)
            geometrical=pose_select(cand,score,pose,g,args.tolerance)
            replacement=random_other_frame_pose(r['frame'],poses_by_frame,procedure_lookup,rng)
            wrong=pose_select(cand,score,replacement,g,args.tolerance) if replacement is not None else None
            output.append(dict(frame=r['frame'],procedure=r['procedure'],g=g,n=ni,covered=m,
                               candidate_recall=m/g,
                               oracle_free=2*m/(g+m),
                               oracle_fixed=m/g if ni>=g else None,
                               oracle_capped=2*m/(g+min(g,ni)),
                               topk_fixed=f1_for_subset(mat,top,g,args.iou),
                               greedy_fixed=f1_for_subset(mat,greedy,g,args.iou),
                               pose_gt=f1_for_subset(mat,geometrical,g,args.iou),
                               pose_wrong_frame=f1_for_subset(mat,wrong,g,args.iou) if wrong is not None else None,
                               positive=True))
        except Exception as ex:
            errors.append({'frame':r['frame'],'error':str(ex)})
            if args.strict:raise
    fields=['frame','procedure','g','n','covered','candidate_recall','oracle_free','oracle_fixed',
            'oracle_capped','topk_fixed','greedy_fixed','pose_gt','pose_wrong_frame','positive']
    csv_write(output,out/'oracle_frames.csv',fields)
    positives=[r for r in output if r['positive']]
    keys=['candidate_recall','oracle_free','oracle_fixed','oracle_capped','topk_fixed','greedy_fixed','pose_gt','pose_wrong_frame']
    cases=per_case_means(positives,keys)
    summary={'frames_requested':len(selected),'frames_evaluated':len(output),
             'positive_frames':len(positives),'reference_instances':sum(r['g'] for r in positives),
             'missing_reference_instances':sum(r['g']-r['covered'] for r in positives),
             'micro_candidate_recall':sum(r['covered'] for r in positives)/sum(r['g'] for r in positives) if positives else None,
             'equal_procedure_means':{k:float(np.mean([v[k] for v in cases.values() if k in v]))
                                    for k in keys if any(k in v for v in cases.values())},
             'pose_minus_topk':bootstrap_diff(cases,'pose_gt','topk_fixed',args.seed),
             'pose_minus_greedy':bootstrap_diff(cases,'pose_gt','greedy_fixed',args.seed),
             'pose_minus_wrong_frame':bootstrap_diff(cases,'pose_gt','pose_wrong_frame',args.seed),
             'oracle_free_minus_topk':bootstrap_diff(cases,'oracle_free','topk_fixed',args.seed),
             'no_wrong_frame_control_count':sum(r['pose_wrong_frame'] is None for r in positives),
             'read_errors':errors[:60],
             'caveats':['GT pose and true count are ORACLES, not deployable results.',
                        'Top-k and greedy controls are pilot comparators, NOT reproduced graph baseline.',
                        'Candidate ceilings apply to this particular candidate pool and IoU threshold.',
                        'Bootstrap is across procedures, not independent frames.',
                        'Wrong-frame poses are a geometry disruption control, not permutation shuffling.',
                        'Results depend on leakage-free upstream candidate generation.']}
    dump(summary,out/'summary.json')
    print(json.dumps(summary,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sp=p.add_subparsers(dest='cmd',required=True)
    inv=sp.add_parser('inventory');inv.add_argument('--root',required=True);inv.add_argument('--masks-root',default=None);inv.add_argument('--out',default='runs/inventory');inv.set_defaults(func=cmd_inventory)
    split=sp.add_parser('split');split.add_argument('--root',required=True);split.add_argument('--masks-root',default=None);split.add_argument('--out',default='runs/splits.csv')
    split.add_argument('--seed',type=int,default=42);split.add_argument('--folds',type=int,default=3);split.add_argument('--val-fraction',type=float,default=0.2);split.set_defaults(func=cmd_split)
    audit=sp.add_parser('audit');audit.add_argument('--root',required=True);audit.add_argument('--masks-root',default=None);audit.add_argument('--out',default='runs/audit')
    audit.add_argument('--split',choices=['training','val','testing'],default='training');audit.add_argument('--max-frames',type=int,default=300)
    audit.add_argument('--visual-limit',type=int,default=30);audit.add_argument('--tolerance',type=int,default=5)
    audit.add_argument('--min-support',type=float,default=0.65);audit.add_argument('--min-margin',type=float,default=0.15)
    audit.set_defaults(func=cmd_audit)
    pa=sp.add_parser('pose-audit');pa.add_argument('--root',required=True)
    pa.add_argument('--masks-root',default=None);pa.add_argument('--out',default='runs/pose_audit')
    pa.add_argument('--split',choices=['training','val','testing'],default='training')
    pa.add_argument('--max-frames',type=int,default=300);pa.add_argument('--visual-limit',type=int,default=20)
    pa.set_defaults(func=cmd_pose_audit)
    ora=sp.add_parser('oracle');ora.add_argument('--root',required=True);ora.add_argument('--masks-root',default=None);ora.add_argument('--candidates',required=True)
    ora.add_argument('--manifest',help='CSV produced by split; only specified subset evaluated')
    ora.add_argument('--subset',default='development_validation',choices=['development_train','development_validation','official_stage1_not_independent','official_test_stage2','official_test_stage3'])
    ora.add_argument('--out',default='runs/oracle');ora.add_argument('--max-frames',type=int,default=0)
    ora.add_argument('--seed',type=int,default=42);ora.add_argument('--iou',type=float,default=0.5)
    ora.add_argument('--threshold',type=float,default=0.5);ora.add_argument('--tolerance',type=int,default=5);ora.add_argument('--strict',action='store_true')
    ora.set_defaults(func=cmd_oracle)
    args=p.parse_args();args.func(args)

if __name__=='__main__':main()
