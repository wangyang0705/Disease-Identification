"""Development-only test of a regularized linear residual learned from east-wall corrections."""

import contextlib
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

from training.calibrate_mural_online_feedback import extract, representative
from training.evaluate_mural import file_digest
from training.evaluate_mural_online_feedback import CHECKPOINT, OUT, application
from training.evaluate_west_classifier import metrics
from training.finetune_mural import write_json


PROTOCOL = dict(
    source='A east train only; simulate the first base error in annotation order on each tile, '
           'and use up to three other correctly predicted train regions from the same tile as '
           'zero-residual anchors. Train-region references only. No use of west or B data.',
    adjustment='Apply a linear residual to log probabilities after the standard GUI morphology prior. '
               'Features are L2-normalized frozen ResNet embeddings, centered at the training mean, '
               'then normalized again. No intercept. On each correction target put half the '
               '(wrong-vs-correct logit gap + 1) on the true class and subtract it from the wrong '
               'class. Fit all stored explicit corrections plus anchors using ridge lambda=1.',
    validation='A east val, spatially separated from train. Report all 28 tiles and a deterministic '
               'nonoverlapping set of tiles on the 1024-aligned grid. A east val was also used '
               'to select the frozen classifier before this trial; this is development evidence.',
    gate='On the full 455 validation instances, overall accuracy must not drop, macro F1 must '
         'improve by >=1 percentage point and no individual class can lose correctly predicted instances.')


def log_scores(rows):
    return np.log(np.maximum(np.array([row['probs'] for row in rows]), 1e-10))


def normalize_centered(features, center):
    x = features.astype(np.float64) - center
    norms = np.maximum(np.linalg.norm(x,axis=1,keepdims=True), 1e-12)
    return x / norms


def fit(train, features, names):
    logs = log_scores(train)
    changed, anchors = [], []
    for image in dict.fromkeys(r['image'] for r in train):
        group = [i for i,r in enumerate(train) if r['image']==image]
        errors = [i for i in group if train[i]['before']!=train[i]['truth']]
        correct = [i for i in group if train[i]['before']==train[i]['truth']]
        changed.extend(errors[:1])
        anchors.extend(correct[:3])
    center = features.mean(axis=0, dtype=np.float64)
    x = normalize_centered(features[changed+anchors], center)
    y = np.zeros((len(x),len(names)))
    for j,i in enumerate(changed):
        true, wrong = names.index(train[i]['truth']), names.index(train[i]['before'])
        half = (logs[i,wrong]-logs[i,true]+1.)/2.
        y[j,true], y[j,wrong] = half,-half
    # Dual ridge; only the labeled correction and anchor rows enter the fit.
    coef = x.T @ np.linalg.solve(x@x.T+np.eye(len(x)),y)
    return center,coef,dict(corrections=len(changed),anchors=len(anchors),
                            correction_class_counts=dict(Counter(train[i]['truth'] for i in changed)),
                            anchor_class_counts=dict(Counter(train[i]['truth'] for i in anchors)))


def evaluate(rows):
    base, updated = metrics(rows,'before'),metrics(rows,'adapted')
    gained = sum(r['adapted']==r['truth']!=r['before'] for r in rows)
    lost = sum(r['before']==r['truth']!=r['adapted'] for r in rows)
    per_class = {label:v['correct']-base['per_class'][label]['correct'] for label,v in updated['per_class'].items()}
    passed = (gained>=lost and updated['macro_f1']-base['macro_f1']>=.01 and min(per_class.values())>=0)
    return dict(instances=len(rows), tiles=len({r['image'] for r in rows}), before=base, after=updated,
                improved_instances=gained, harmed_instances=lost, correct_delta_by_class=per_class, gate_pass=passed)


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with TemporaryDirectory(prefix='mural_feedback_head_') as tmp, contextlib.ExitStack() as stack:
        app = application(Path(tmp)/'empty.sqlite3',stack)
        train, train_vec, train_xy, names = extract(app,'train')
        center,coef,training = fit(train,train_vec,names)
        val,vectors,val_xy,order = extract(app,'val')
        if names!=order or set(train_xy)&set(val_xy) or len(train)!=1351 or len(val)!=455:
            raise ValueError('Unexpected frozen train/validation identity')
        if any(abs(x-a)<1024 and abs(y-b)<1024 for x,y in train_xy.values() for a,b in val_xy.values()):
            raise ValueError('A train and validation tile footprints overlap')
        adapted = log_scores(val) + normalize_centered(vectors,center)@coef
        for row,idx in zip(val,adapted.argmax(1)):
            row['adapted'] = names[idx]
        all_tiles = evaluate(val)
        aligned = representative(val_xy, val_xy)
        subset = evaluate([r for r in val if r['image'] in aligned])
    OUT.mkdir(parents=True,exist_ok=True)
    write_json(OUT/'east_linear_residual.json',dict(protocol=PROTOCOL,checkpoint_sha256=file_digest(CHECKPOINT),
               training_tiles=len(train_xy),training_instances=len(train),training=training,
               full_validation=all_tiles,nonoverlap_validation=subset,aligned_val_tiles=sorted(aligned)))
    for name,group in [('validation',all_tiles),('nonoverlap',subset)]:
        print(name,group['before']['correct'],group['after']['correct'],group['before']['macro_f1'],
              group['after']['macro_f1'],group['correct_delta_by_class'],group['gate_pass'])


if __name__=='__main__':
    main()
