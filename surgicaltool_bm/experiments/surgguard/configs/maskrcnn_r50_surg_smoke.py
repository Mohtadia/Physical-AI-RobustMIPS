# Smoke run: 64 train frames, 24 Stage-1 validation frames; not a performance claim.
_base_ = ['./maskrcnn_r50_surg_v1.py']
train_dataloader = dict(dataset=dict(ann_file='/path/to/local-project/ROBUST_MIPS_PIT_WORKSPACE_20261021_004037/surgicaltool_bm/ablations/surgguard/data/seg_smoke_train.json'))
val_dataloader = dict(dataset=dict(ann_file='/path/to/local-project/ROBUST_MIPS_PIT_WORKSPACE_20261021_004037/surgicaltool_bm/ablations/surgguard/data/seg_smoke_val_stage1.json'))
test_dataloader = val_dataloader
val_evaluator = dict(ann_file='/path/to/local-project/ROBUST_MIPS_PIT_WORKSPACE_20261021_004037/surgicaltool_bm/ablations/surgguard/data/seg_smoke_val_stage1.json')
test_evaluator = val_evaluator
train_cfg = dict(max_epochs=1, val_interval=1)
param_scheduler = []
default_hooks = dict(logger=dict(interval=5))
