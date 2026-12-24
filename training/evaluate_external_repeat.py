"""Freeze nine zero-click predictions before independent labeling, then score saved masks."""

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch

from mural_auto_segmenter import MuralAutoSegmenter
from training.evaluate_auto_workflow import SAM_WEIGHTS, evaluate_tile, summarize, write_csv
from training.evaluate_mural import file_digest
from training.evaluate_mural_multiseed import METHODS, OUT, SEEDS, checkpoint_path, summarize_tiles
from training.evaluate_west_pilot import load_tiles
from training.prepare_external_repeat import OUTPUT, PACKET


RESULTS = OUTPUT / 'prospective_16'


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf8')
    tmp.replace(path)


def inputs():
    with (PACKET / 'tiles.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    names = [r['filename'] for r in rows]
    if len(rows) != 16 or len(set(names)) != 16 or any(Path(n).name != n for n in names):
        raise ValueError('Expected sixteen distinct fixed-packet filenames')
    for r in rows:
        if file_digest(PACKET / 'Images' / r['filename']) != r['sha256']:
            raise ValueError(f"Unexpected source image: {r['filename']}")
    return rows


def model_for(method, seed, weights):
    if method == 'unet':
        return MuralAutoSegmenter(weights)
    if method == 'independent':
        from training.independent_mural_baseline import IndependentSegmenter
        return IndependentSegmenter(weights)
    from mural_auto_proposals import SAMProposalSegmenter
    model = SAMProposalSegmenter()
    if seed != 42:
        model.unet = MuralAutoSegmenter(weights)
    return model


def validate_run(directory, rows):
    record = read(directory / 'freeze.json')
    if record['packet_sha256'] != file_digest(PACKET / 'tiles.csv') or set(record['masks']) != {r['filename'] for r in rows}:
        raise ValueError(f'Frozen sample differs: {directory}')
    for name, sha in record['masks'].items():
        if file_digest(directory / name) != sha:
            raise ValueError(f'Frozen prediction differs: {directory / name}')
    return record


@torch.inference_mode()
def freeze(method, seed):
    rows = inputs()
    directory = RESULTS / method / f'seed_{seed}'
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / 'freeze.json').is_file():
        validate_run(directory, rows)
        return
    if any((PACKET / 'Images').glob('*.json')):
        raise ValueError('Reference labeling already started. New pre-label freezes cannot be declared.')
    weights = checkpoint_path(method, seed)
    config = read(weights.with_name('metrics.json'))
    sha = file_digest(weights)
    if sha != config['checkpoint_sha256'] or seed != config['seed']:
        raise ValueError(f'Frozen training provenance differs: {weights}')
    sam_sha = None
    if method == 'sam-proposals':
        sam_sha = file_digest(SAM_WEIGHTS)
        if sam_sha != read(Path('train_logs/mural_decoder_v1/comparison.json'))['deployment']['sha256']:
            raise ValueError('Frozen SAM weights differ')
    model = model_for(method, seed, weights)
    masks = {}
    for row in rows:
        name = row['filename']
        rgb = cv2.cvtColor(cv2.imread(str(PACKET / 'Images' / name)), cv2.COLOR_BGR2RGB)
        mask = model.predict(rgb)
        if mask.dtype != bool or mask.shape != rgb.shape[:2]:
            raise ValueError(f'Invalid native mask for {name}')
        path = directory / name
        if not cv2.imwrite(str(path), mask.astype(np.uint8) * 255):
            raise OSError(path)
        masks[name] = file_digest(path)
    if any((PACKET / 'Images').glob('*.json')):
        raise ValueError('Reference labeling started during the freeze; timing requires review')
    save(directory / 'freeze.json', dict(method=method, seed=seed, completed_utc=datetime.now(timezone.utc).isoformat(),
         packet_sha256=file_digest(PACKET/'tiles.csv'), checkpoint=str(weights), checkpoint_sha256=sha,
         sam_sha256=sam_sha, reference_json_present=0, masks=masks))
    validate_run(directory, rows)
    print(f'{method} seed {seed}: {len(masks)} verified binary masks', flush=True)


def lock():
    rows = inputs()
    ranking_path = OUT / 'ranking.json'
    ranking = read(ranking_path)
    winner = ranking['individual_validation_winner']
    runs = {}
    for method in METHODS:
        for seed in SEEDS:
            directory = RESULTS / method / f'seed_{seed}'
            frozen = validate_run(directory, rows)
            val = read(OUT / method / f'seed_{seed}' / 'east_val.json')['metadata']
            if (frozen['method'], frozen['seed'], frozen['checkpoint_sha256']) != (method, seed, val['checkpoint_sha256']):
                raise ValueError(f'Validation and prospective identities differ: {directory}')
            runs[f'{method}/{seed}'] = file_digest(directory / 'freeze.json')
    spec = dict(packet_sha256=file_digest(PACKET/'tiles.csv'), training_validation_ranking_sha256=file_digest(ranking_path),
                primary_method=winner['method'], primary_seed=winner['seed'],
                primary_endpoint='One-to-one class-agnostic lesion recall at IoU >= 0.70 on all 16 tiles.',
                supplementary='Pixel IoU and precision, all family/seed comparisons, and results by wall.', runs=runs)
    path = RESULTS/'selection.json'
    if path.exists():
        old = read(path)
        if {k:old[k] for k in spec} != spec:
            raise ValueError('Existing selection differs; review the recorded prospective analysis')
    else:
        if any((PACKET / 'Images').glob('*.json')):
            raise ValueError('Record actual timing before declaring a pre-label selection')
        save(path, dict(**spec, completed_utc=datetime.now(timezone.utc).isoformat()))
    print(f"Locked {winner['method']} seed {winner['seed']} as primary; verified {len(runs)*len(rows)} masks")


class SavedMask:
    def __init__(self, path):
        self.path = path

    def predict(self, rgb):
        mask = cv2.imread(str(self.path), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != rgb.shape[:2] or not np.isin(mask, [0, 255]).all():
            raise ValueError(f'Invalid frozen mask: {self.path}')
        return mask == 255


def score():
    selection = read(RESULTS / 'selection.json')
    rows = inputs()
    if selection['packet_sha256'] != file_digest(PACKET / 'tiles.csv'):
        raise ValueError('Selection and reference manifest differ')
    tiles, references = load_tiles(PACKET)
    walls = {row['filename']:row['source'] for row in rows}
    table, per_tile = [], []
    for method in METHODS:
        for seed in SEEDS:
            directory = RESULTS / method / f'seed_{seed}'
            if selection['runs'][f'{method}/{seed}'] != file_digest(directory/'freeze.json'):
                raise ValueError(f'Run differs from selection: {directory}')
            validate_run(directory, rows)
            by_group = {}
            for path, entries in tiles.items():
                result, instances = evaluate_tile(path, entries, SavedMask(directory / path.name), None)
                metrics = result['auto']
                per_tile.append(dict(method=method, seed=seed, image=path.as_posix(),
                                     wall=walls[path.name], targets=result['instances'],
                                     image_pixels=result['pixels'],
                                     **{key: metrics[key] for key in ('tp50', 'tp70', 'predictions',
                                                                      'gt_pixels', 'pred_pixels', 'intersection', 'union')}))
                for group in ('all', walls[path.name]):
                    summary_tiles, summary_cases = by_group.setdefault(group, ([], []))
                    summary_tiles.append(result)
                    summary_cases.extend(instances)
            detailed = {}
            for group, (group_tiles, cases) in by_group.items():
                primary = (method, seed) == (selection['primary_method'], selection['primary_seed']) and group == 'all'
                table.append(dict(primary=primary, method=method, seed=seed, group=group, **summarize_tiles(group_tiles)))
                detailed[group] = summarize(group_tiles, cases, 'auto')
            save(directory/'scored.json', dict(reference_digests=references, results=detailed))
    write_csv(RESULTS / 'scored.csv', table)
    write_csv(RESULTS / 'per_tile.csv', per_tile)
    print('Scored the original fixed predictions on all 16 manually reviewed tiles.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze','lock','score'))
    parser.add_argument('--method', choices=METHODS, nargs='+', default=METHODS)
    parser.add_argument('--seed', choices=SEEDS, type=int, nargs='+', default=SEEDS)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.action == 'freeze':
        for method in args.method:
            for seed in args.seed:
                freeze(method, seed)
    elif args.action == 'lock':
        lock()
    else:
        score()


if __name__ == '__main__':
    main()
