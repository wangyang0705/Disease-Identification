"""Calibrate cross-image correction transfer on building A east training/validation tiles."""

import contextlib
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
import torch

import mural_classifier_memory as memory
from training.evaluate_auto_workflow import read_cohort, write_csv
from training.evaluate_mural import file_digest
from training.evaluate_mural_online_feedback import CHECKPOINT, OUT, application, mask_for, predict
from training.evaluate_west_classifier import LABELS, metrics
from training.finetune_mural import write_json


GRID = (0.80, 0.85, 0.90, 0.925, 0.95, 0.97)
SUPPORT = (2, 3)


def representative(paths, coordinates):
    """Take nonoverlapping tiles on a fixed spatial grid independent of their labels."""
    selected = {name for name in paths if all(i % 1024 == 0 for i in coordinates[name])}
    boxes = [coordinates[name] for name in selected]
    for i, (x, y) in enumerate(boxes):
        if any(abs(x - a) < 1024 and abs(y - b) < 1024 for a, b in boxes[:i]):
            raise ValueError('Spatial sensitivity subset overlaps')
    return selected


def extract(app, cohort):
    tiles, files, _ = read_cohort('east_' + cohort, None)
    features, rows = [], []
    names = [app.idx_to_class[i] for i in range(len(app.idx_to_class))]
    base_predict = app.correction_memory.predict

    def capture(checkpoint, region, source, embedding, classes, probabilities, **spatial):
        # Capture the exact features used by the GUI, including its crack adjustment.
        decision = base_predict(checkpoint, region, source, embedding, classes, probabilities, **spatial)
        if decision.source != 'base':
            raise ValueError('Feature extraction requires an empty correction memory')
        features.append(embedding / np.linalg.norm(embedding))
        rows.append(dict(region=region, source=source, probs=decision.probabilities))
        return decision

    with patch.object(app.correction_memory, 'predict', capture):
        for path, entries in tiles.items():
            rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            source = memory.image_key(rgb)
            for target, (_, obj) in enumerate(entries, 1):
                mask = mask_for(obj, rgb.shape[:2])
                before = predict(app, rgb, mask, source)
                rows[-1].update(image=path.as_posix(), target=target, truth=LABELS[obj.name], before=before)
    coords = {name: item['xy'] for name, item in files.items()}
    return rows, np.asarray(features, dtype=np.float32), coords, names


def summary(rows, tiles, weights):
    selected = [r for r in rows if r['image'] in tiles]
    net = dict.fromkeys(tiles, 0)
    counts = Counter(r['image'] for r in selected)
    helped = harmed = 0
    for row in selected:
        before = row['before'] == row['truth']
        after = row['online'] == row['truth']
        delta = int(after) - int(before)
        net[row['image']] += delta
        helped += delta > 0
        harmed += delta < 0

    base = metrics(selected, 'before')
    result = metrics(selected, 'online')
    ordered = sorted(tiles)
    differences = (weights @ [net[name] for name in ordered]) / (weights @ [counts[name] for name in ordered])
    return dict(
        tiles=len(tiles), instances=len(selected), baseline_correct=base['correct'], correct=result['correct'],
        accuracy=result['accuracy'], macro_f1=result['macro_f1'], macro_f1_difference=result['macro_f1'] - base['macro_f1'],
        helped=helped, harmed=harmed, improved_tiles=sum(v > 0 for v in net.values()),
        worsened_tiles=sum(v < 0 for v in net.values()),
        conditional_bootstrap_difference_pp=np.quantile(100 * differences, [0.025, 0.975]).tolist(),
        correct_difference_per_class={
            name: result['per_class'][name]['correct'] - base['per_class'][name]['correct'] for name in LABELS.values()
        },
    )


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with TemporaryDirectory(prefix='mural_east_cal_') as folder, contextlib.ExitStack() as stack:
        app = application(Path(folder) / 'east.sqlite3', stack)
        train, train_features, train_xy, names = extract(app, 'train')
        validation, validation_features, val_xy, _ = extract(app, 'val')
        for x, y in train_xy.values():
            if any(abs(x - a) < 1024 and abs(y - b) < 1024 for a, b in val_xy.values()):
                raise ValueError('Training corrections and validation overlap')
        seed_tiles = representative(train_xy, train_xy)
        subset = frozenset(representative(val_xy, val_xy))
        all_tiles = frozenset(val_xy)
        bank = [i for i, r in enumerate(train) if r['image'] in seed_tiles and r['before'] != r['truth']]
        checkpoint = app.classifier_checkpoint_key
        for i in bank:
            row = train[i]
            app.correction_memory.learn(checkpoint, row['region'], row['source'], train_features[i], row['truth'])

        rng = np.random.default_rng(20261130)
        weights = {
            group: rng.multinomial(len(group), np.full(len(group), 1 / len(group)), size=5000)
            for group in (all_tiles, subset)
        }
        settings = []
        for cosine in GRID:
            for support in SUPPORT:
                applied = 0
                with patch.multiple(memory, MIN_COSINE=cosine, MIN_IMAGES=support):
                    for row, vector in zip(validation, validation_features):
                        decision = app.correction_memory.predict(
                            checkpoint, row['region'], row['source'], vector, names, row['probs']
                        )
                        if decision.source == 'exact':
                            raise ValueError('Validation contains a corrected training sample')
                        row['online'] = decision.label
                        applied += decision.source == 'similar'
                full = summary(validation, all_tiles, weights[all_tiles])
                independent = summary(validation, subset, weights[subset])
                qualified = (
                    full['correct'] > full['baseline_correct'] and full['macro_f1_difference'] >= 0
                    and independent['conditional_bootstrap_difference_pp'][0] > 0
                    and independent['macro_f1_difference'] >= 0
                )
                settings.append(dict(
                    cosine=cosine, support=support, coverage=applied, all_validation=full,
                    nonoverlap_validation=independent, development_gate=qualified,
                ))

    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / 'east_calibration.json', dict(
        protocol='A-east TRAIN corrections on 1024px source-aligned, nonoverlapping tiles only. Score on '
                 'spatially separate A-east VAL tiles, then on a nonoverlapping grid subset. Classifier inputs '
                 'and transfer votes use production code. Conditional 5000 paired tile-bootstrap intervals on '
                 'the nonoverlapping subset are exploratory and conditional on one wall. Full-validation '
                 'intervals ignore tile overlap. No B or west data were used to choose the grid.',
        gate='Require a positive net gain and no macro-F1 loss on full VAL, plus a strictly positive lower '
             'paired 95% tile-bootstrap accuracy difference and no macro-F1 loss on its nonoverlapping subset.',
        training_tiles=len(train_xy), training_instances=len(train),
        training_cells=sorted(seed_tiles), training_feedback_items=len(bank),
        training_feedback_class_counts=dict(Counter(train[i]['truth'] for i in bank)),
        validation_cells=sorted(subset), checkpoint_sha256=file_digest(CHECKPOINT),
        maximum_transfer_weight=memory.MAX_TRANSFER_WEIGHT, current_cosine=memory.MIN_COSINE,
        current_support=memory.MIN_IMAGES, settings=settings,
    ))
    write_csv(OUT / 'east_calibration.csv', [
        dict(cosine=s['cosine'], support=s['support'], transferred=s['coverage'], base=s['all_validation']['baseline_correct'],
             learned=s['all_validation']['correct'], help=s['all_validation']['helped'], harm=s['all_validation']['harmed'],
             nonoverlap_help=s['nonoverlap_validation']['helped'], nonoverlap_harm=s['nonoverlap_validation']['harmed'],
             lower_pp=s['nonoverlap_validation']['conditional_bootstrap_difference_pp'][0], gate=s['development_gate'])
        for s in settings
    ])
    qualifying = [(s['cosine'], s['support']) for s in settings if s['development_gate']]
    print('Train bank, val subset, qualifying settings:', len(bank), len(subset), qualifying, flush=True)


if __name__ == '__main__':
    main()
