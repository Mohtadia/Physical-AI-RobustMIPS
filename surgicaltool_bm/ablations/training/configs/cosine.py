_base_ = './control.py'
param_scheduler = [
    dict(type='LinearLR', begin=0, end=500, by_epoch=False, start_factor=1e-5),
    dict(type='CosineAnnealingLR', begin=5, end=600, T_max=595,
         by_epoch=True, convert_to_iter_based=True, eta_min=5e-6),
]
work_dir = 'ablations/training/results/cosine'
