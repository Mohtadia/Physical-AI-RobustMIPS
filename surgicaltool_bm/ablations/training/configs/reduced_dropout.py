_base_ = './control.py'
# Modify both the dataset pipeline and its named copy, preserving stage two.
train_pipeline = _base_.train_pipeline
for transform in train_pipeline:
    if transform['type'] == 'Albumentation':
        for augmentation in transform['transforms']:
            if augmentation['type'] == 'CoarseDropout':
                augmentation['p'] = 0.5
train_dataloader = dict(dataset=dict(pipeline=train_pipeline))
work_dir = 'ablations/training/results/reduced_dropout'
