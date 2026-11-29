#!/usr/bin/env python3
"""Stage-1 DEVELOPMENT diagnostic of incremental geometry value beyond confidence+mask score.

Uses 5-fold surgical-sequence-disjoint out-of-fold logistic regression. Does not
run neural inference. Resamples sequences in paired cluster bootstrap for
exploratory confidence intervals; it does not account for retraining uncertainty
or mask checkpoint selection on Stage 1. Only GT-matched instances evaluated.
"""
import argparse
import json
from pathlib import Path
from collections import Counter

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CONF = ('pose_confidence', 'lowest_keypoint_confidence')
MASK = ('mask_confidence',)
GEOM = ('endpoint_mask_distance', 'shaft_outside_fraction', 'jaws_outside_fraction',
        'association_ambiguity', 'jaw_opening_normalized', 'mask_available')
FEATURE_SETS = {
    'confidence': CONF,
    'confidence_mask': CONF + MASK,
    'confidence_geometry': CONF + GEOM,
    'confidence_mask_geometry': CONF + MASK + GEOM,
}


def scalar_metrics(y, scores):
    if np.unique(y).size != 2:
        return {'auc': None, 'auprc': None}
    return {'auc': float(roc_auc_score(y, scores)),
            'auprc': float(average_precision_score(y, scores))}


def run(args):
    if args.folds < 2 or args.bootstrap < 0 or not 0 < args.budget < 1:
        raise ValueError('Use folds>=2, bootstrap>=0, 0<budget<1')
    data = json.loads(Path(args.input).read_text())
    all_rows = data['rows']
    rows = [r for r in all_rows if r.get('gt_error_px') is not None]
    if not rows:
        raise ValueError('No matched rows')
    groups = np.asarray([r.get('procedure_id') or '/'.join(r['image_id'].split('/')[:4]) for r in rows])
    unique_groups = np.unique(groups)
    if len(unique_groups) < args.folds:
        raise ValueError(f'Only {len(unique_groups)} sequence groups, need >= {args.folds}')
    errors = np.array([float(r['gt_error_px']) for r in rows])
    matrices = {model: np.asarray([
        [float(r.get('features', {}).get(f, np.nan)) for f in fields]
        for r in rows], dtype=float) for model, fields in FEATURE_SETS.items()}
    if not np.isfinite(matrices['confidence']).all():
        raise ValueError('Nonfinite RTMPose confidence')
    # Note: GroupKFold is not stratified. Report per-fold positive counts.
    folds = list(GroupKFold(n_splits=args.folds).split(matrices['confidence'], groups=groups))
    stats = data.get('image_stats', [])
    gt_active = sum(int(s.get('n_annotated_active_poses', 0)) for s in stats)
    gt_matched = sum(int(s.get('n_gt_matched_predictions', 0)) for s in stats)
    print(f'Stage-1 DEVELOPMENT ONLY | matched={len(rows)} / predictions={len(all_rows)} '
          f'| unmatched predictions={len(all_rows)-len(rows)} | sequences={len(unique_groups)}')
    if stats:
        print(f'Annotated active GT={gt_active} | GT matched={gt_matched} '
              f'| unmatched active GT={gt_active-gt_matched}')
    print('IMPORTANT: Mask checkpoint selected on Stage 1; no independent test claim.')
    output = {'note':'Stage-1 development only; paired sequence-bootstrap exploratory',
              'settings':vars(args), 'n_matched':len(rows),
              'n_unmatched_predictions':len(all_rows)-len(rows),
              'n_sequences':len(unique_groups),'n_unmatched_active_gt':gt_active-gt_matched if stats else None,
              'thresholds':{}}
    for cutoff in (10, 20, 50):
        y = (errors > cutoff).astype(int)
        pred = {}
        selections = {}
        folds_info = []
        for k, (tr, te) in enumerate(folds, 1):
            if np.unique(y[tr]).size < 2:
                raise ValueError(f'One-class training fold {k} at threshold={cutoff}; reduce folds')
            folds_info.append({'fold':k,'n_test':len(te),'positives':int(y[te].sum()),
                               'test_sequences':sorted(set(groups[te].tolist()))})
        for name, X in matrices.items():
            p = np.full(len(y), np.nan)
            selected = np.zeros(len(y), dtype=bool)
            for tr, te in folds:
                clf = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                                    LogisticRegression(C=1., max_iter=2000, random_state=args.seed))
                clf.fit(X[tr], y[tr])
                score = clf.predict_proba(X[te])[:, 1]
                p[te] = score
                n_sel = max(1, int(np.ceil(args.budget * len(te))))
                selected[te[np.argsort(-score, kind='stable')[:n_sel]]] = True
            if not np.isfinite(p).all():
                raise ValueError(f'Missing scores for {name}')
            pred[name] = p
            selections[name] = selected
        rng = np.random.default_rng(args.seed + cutoff)
        comparisons = [('confidence_mask', 'confidence'),
                       ('confidence_mask_geometry', 'confidence_mask'),
                       ('confidence_geometry', 'confidence'),
                       ('confidence_mask_geometry', 'confidence')]
        comparisons_output = {}
        for a, b in comparisons:
            diffs_auc, diffs_ap = [], []
            for _ in range(args.bootstrap):
                drawn = rng.choice(unique_groups, size=len(unique_groups), replace=True)
                idx = np.concatenate([np.flatnonzero(groups == g) for g in drawn])
                if np.unique(y[idx]).size < 2:
                    continue
                diffs_auc.append(float(roc_auc_score(y[idx], pred[a][idx]) -
                                       roc_auc_score(y[idx], pred[b][idx])))
                diffs_ap.append(float(average_precision_score(y[idx], pred[a][idx]) -
                                      average_precision_score(y[idx], pred[b][idx])))
            point_auc = float(roc_auc_score(y, pred[a]) - roc_auc_score(y, pred[b]))
            point_ap = float(average_precision_score(y, pred[a]) - average_precision_score(y, pred[b]))
            def interval(v):
                return [float(z) for z in np.percentile(v,[2.5,97.5])] if len(v) > 25 else None
            comparisons_output[f'{a}_minus_{b}'] = {
                'delta_auc': point_auc, 'delta_auprc': point_ap,
                'bootstrap_ci_auc_95pct': interval(diffs_auc),
                'bootstrap_ci_auprc_95pct': interval(diffs_ap),
                'bootstrap_valid':len(diffs_auc)}
        model_stats = {}
        print(f'\nError >{cutoff}px: positive={int(y.sum())}/{len(y)} ({y.mean():.1%})')
        for name, p in pred.items():
            m = scalar_metrics(y, p)
            sel = selections[name]
            tp = int(np.count_nonzero((y == 1) & sel))
            fp = int(np.count_nonzero((y == 0) & sel))
            m.update({'recall_at_budget':tp/max(1,int(y.sum())),
                      'fpr_at_budget':fp/max(1,int((y==0).sum())),
                      'budget_actual':float(sel.mean())})
            model_stats[name] = m
            print(f'  {name:26s} AUC={m["auc"]:.4f} AP={m["auprc"]:.4f} '
                  f'Recall@{args.budget:.0%}={m["recall_at_budget"]:.1%}')
        print('  Paired incremental comparisons (95% *exploratory* sequence bootstrap):')
        for key, m in comparisons_output.items():
            print(f'    {key}: DeltaAUC={m["delta_auc"]:+.4f} '
                  f'CI={m["bootstrap_ci_auc_95pct"]} '
                  f'DeltaAP={m["delta_auprc"]:+.4f}')
        output['thresholds'][str(cutoff)] = {'positives':int(y.sum()),
            'prevalence':float(y.mean()),'models':model_stats,
            'comparisons':comparisons_output,'folds':folds_info}
    p = Path(args.output)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(output, indent=2))
    print(f'\nSaved {p}')
    print('Next: audit missed GT and evaluate an untouched Stage 2/3 set; do not claim safety.')


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--input', default='ablations/surgguard/stage1_fusion_all.json')
    parser.add_argument('--output', default='ablations/surgguard/incremental_geometry_v3_results.json')
    parser.add_argument('--folds',type=int,default=5)
    parser.add_argument('--bootstrap',type=int,default=1000)
    parser.add_argument('--seed',type=int,default=21)
    parser.add_argument('--budget',type=float,default=.20)
    run(parser.parse_args())
