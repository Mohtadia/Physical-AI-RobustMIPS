import sys
import tempfile
import unittest
import json
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase0 import discover, record_poses, cmd_inventory, cmd_pose_audit, cmd_split, cmd_audit, parse_flat_name
from types import SimpleNamespace


class FlatDatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        images = []
        anns = []
        for idx, proc in enumerate(('10','11','12','13')):
            name=f'Training__Proctocolectomy__{proc}__100500.png'
            file=self.root/'training'/'img'/name
            file.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.zeros((25,30,3),np.uint8)).save(file)
            images.append(dict(id=idx,file_name='dataset/training/img/'+name,width=30,height=25))
            if idx == 1:
                # Official converter's false pose placeholder for empty frames.
                anns.append(dict(id=idx,image_id=idx,num_keypoints=0,bbox=[0,0,0,0],keypoints=[0]*12))
            else:
                anns.append(dict(id=idx,image_id=idx,num_keypoints=2,bbox=[3,2,9,15],
                                 keypoints=[0,0,0,6,8,2,7,10,2,0,0,0]))
        (self.root/'cocoformat_train.json').write_text(json.dumps(dict(images=images,annotations=anns)), encoding='utf-8')

    def tearDown(self):
        self.tmp.cleanup()

    def test_record_association_and_empty_placeholder(self):
        records=discover(self.root)
        self.assertEqual(len(records),4)
        self.assertEqual(len({r['procedure'] for r in records}),4)
        self.assertEqual(sum(len(record_poses(r)) for r in records),3)
        self.assertEqual(len(record_poses([r for r in records if r['procedure'].endswith('/11')][0])),0)

    def test_pose_audit(self):
        out=self.root/'out'
        cmd_pose_audit(SimpleNamespace(root=self.root,masks_root=None,split='training',max_frames=0,
                                       visual_limit=0,out=out))
        obj=json.loads((out/'summary.json').read_text())
        self.assertEqual(obj['frames_evaluated'],4)
        self.assertEqual(obj['poses'],3)
        self.assertEqual(obj['empty_pose_frames'],1)
        self.assertEqual(obj['masks_present'],0)

    def test_inventory_and_splits(self):
        inv_out=self.root/'inventory'
        cmd_inventory(SimpleNamespace(root=self.root,masks_root=None,out=inv_out))
        report=json.loads((inv_out/'inventory.json').read_text())
        self.assertEqual(report['images_present'],4)
        self.assertEqual(report['instance_masks_missing'],4)
        split_csv=self.root/'splits.csv'
        cmd_split(SimpleNamespace(root=self.root,masks_root=None,seed=42,folds=3,
                                  val_fraction=0.2,out=split_csv))
        import csv
        with split_csv.open() as f: entries=list(csv.DictReader(f))
        self.assertEqual(len(entries),4)
        self.assertEqual(len({r['procedure'] for r in entries if r['subset']=='development_validation'}),1)
        self.assertEqual(len({r['procedure'] for r in entries if r['subset']=='development_train'}),3)

    def test_missing_masks_produces_actionable_failure(self):
        with self.assertRaisesRegex(FileNotFoundError, 'Use pose-audit now'):
            cmd_audit(SimpleNamespace(root=self.root,masks_root=None,split='training',max_frames=2,
                       out=self.root/'audit',tolerance=5,min_support=.65,min_margin=.15,visual_limit=0))

    def test_original_mask_index(self):
        target=self.root/'original'/'Training'/'Proctocolectomy'/'10'/'100500'
        target.mkdir(parents=True)
        Image.fromarray(np.zeros((25,30),np.uint8)).save(target/'instrument_instances.png')
        rec=discover(self.root, self.root/'original')
        self.assertEqual(sum(r['mask'].exists() for r in rec),1)

    def test_realistic_testing_stage_filenames(self):
        examples = [
            ('Testing__Stage_1__Proctocolectomy__1__123456.png', 'stage1', 'Proctocolectomy', '1', '123456'),
            ('Testing__Stage_2__Rectal_resection__3__141000.png', 'stage2', 'Rectal_resection', '3', '141000'),
            ('Testing__Stage_3__Sigmoid__5__175000.png', 'stage3', 'Sigmoid', '5', '175000'),
            ('Testing_stage3__Sigmoid__4__701.png', 'stage3', 'Sigmoid', '4', '701'),
            ('Training__Proctocolectomy__10__100500.png', 'training', 'Proctocolectomy', '10', '100500'),
        ]
        for name, stage, surgery, proc, frame in examples:
            with self.subTest(name=name):
                x=parse_flat_name(name)
                self.assertEqual((x['stage'],x['surgery'],x['procedure_id'],x['frame_id']),
                                 (stage,surgery,proc,frame))
        for invalid in ('Testing__Stage_4__Sigmoid__1__100.png',
                        'Testing__Sigmoid__1__100.png'):
            with self.assertRaises(ValueError):
                parse_flat_name(invalid)

    def test_realistic_val_testing_coco_and_split(self):
        layouts=[
            ('val','cocoformat_val.json',[
                'Testing__Stage_1__Proctocolectomy__1__123456.png',
                'Testing__Stage_1__Proctocolectomy__1__141000.png']),
            ('testing','cocoformat_test.json',[
                'Testing__Stage_2__Proctocolectomy__1__123456.png',
                'Testing__Stage_3__Sigmoid__3__456000.png']),
        ]
        for split,cofile,names in layouts:
            imgs=[];anns=[]
            for idx,name in enumerate(names):
                path=self.root/split/'img'/name
                path.parent.mkdir(parents=True,exist_ok=True)
                Image.fromarray(np.zeros((25,30,3),np.uint8)).save(path)
                imgs.append({'id':idx,'file_name':'dataset/'+split+'/img/'+name,'width':30,'height':25})
                anns.append({'id':idx,'image_id':idx,'num_keypoints':0,'bbox':[0,0,0,0],'keypoints':[0]*12})
            (self.root/cofile).write_text(json.dumps({'images':imgs,'annotations':anns}))
        records=discover(self.root)
        self.assertEqual(len(records),8)
        self.assertEqual(sum(r['stage']=='stage1' for r in records),2)
        self.assertEqual(sum(r['stage']=='stage2' for r in records),1)
        self.assertEqual(sum(r['stage']=='stage3' for r in records),1)
        cmd_inventory(SimpleNamespace(root=self.root,masks_root=None,out=self.root/'inv'))
        cmd_pose_audit(SimpleNamespace(root=self.root,masks_root=None,split='val',max_frames=0,
                                       visual_limit=0,out=self.root/'pa'))
        self.assertEqual(json.loads((self.root/'pa'/'summary.json').read_text())['empty_pose_frames'],2)
        split_path=self.root/'split.csv'
        cmd_split(SimpleNamespace(root=self.root,masks_root=None,seed=42,folds=3,
                                  val_fraction=0.2,out=split_path))
        import csv
        with split_path.open() as f: rows=list(csv.DictReader(f))
        lookup={r['frame']:r for r in rows}
        self.assertEqual(len(lookup),8)
        self.assertEqual(sum(r['subset']=='official_stage1_not_independent' for r in rows),2)
        self.assertEqual(sum(r['subset']=='official_test_stage2' for r in rows),1)
        self.assertEqual(sum(r['subset']=='official_test_stage3' for r in rows),1)

    def test_parse(self):
        obj=parse_flat_name('Testing_stage3__Sigmoid__4__701.png')
        self.assertEqual(obj['stage'],'stage3')
        self.assertEqual(obj['procedure_id'],'4')

if __name__=='__main__': unittest.main()
