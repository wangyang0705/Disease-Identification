"""Durable instance masks for the blinded human review packet."""

import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from segmentation_result import SegmentationResult


ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / 'mural_dataset_external/operator_review_01'
OUTPUT = ROOT / 'train_logs/mural_multiseed_v1/operator_review'
MODELS = {
    'train_logs/mural_auto_v1/weights.pth': 'ccc21d51e304eedbaca944f4018b359f61a5adc778fcaf199e3e4c336c863c4a',
    'mural_dataset/trained_sam2_model_best.pth': '81cfcc85a33755eb180e12082dce45e751e6e7c55d6c8416389770434177f6a7',
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def load_packet(folder):
    with (folder / 'tiles.csv').open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    images = folder / 'Images'
    names = [row['filename'] for row in rows]
    if not names or len(set(names)) != len(names) or set(names) != {p.name for p in images.glob('*.png')}:
        raise ValueError('Operator manifest and PNG files differ')
    if any(p.suffix.lower() == '.json' for p in images.iterdir()):
        raise ValueError('Move annotation files out of the blinded operator Images folder')
    for row in rows:
        if digest(images / row['filename']) != row['sha256']:
            raise ValueError('Operator image checksum differs: ' + row['filename'])
    return rows


def record_path(directory, name):
    return directory / (Path(name).stem + '.npz')


def same_region(a, b):
    return a.bbox == b.bbox and np.array_equal(a.mask, b.mask)


def dispositions(initial, confirmed, pending=()):
    originals = {r.candidate_id: r for r in initial}
    if set(originals) != set(range(1, len(initial) + 1)) or any(r.source != 'automatic' for r in initial):
        raise ValueError('Invalid initial candidate IDs or sources')
    pending_ids = [r.candidate_id for r in pending]
    retained = [r.candidate_id for r in confirmed if r.candidate_id is not None]
    seen = pending_ids + retained
    if len(set(seen)) != len(seen) or not set(seen) <= originals.keys():
        raise ValueError('Duplicate or unknown candidate in review')
    if any(r.source != 'automatic' or not same_region(originals[r.candidate_id], r) for r in pending):
        raise ValueError('An unreviewed mask differs from the original candidate')
    decisions = {'accepted': [], 'removed': sorted(set(originals) - set(seen)), 'replaced': [], 'added': []}
    for final_index, r in enumerate(confirmed, 1):
        cid = r.candidate_id
        if cid is None and r.source in {'manual', 'sam2_prompt', 'sam2_sliding', 'sam2_corrected'}:
            decisions['added'].append(final_index)
        elif cid is not None and r.source == 'sam2_corrected':
            decisions['replaced'].append(cid)
        elif cid is not None and r.source == 'automatic' and same_region(originals[cid], r):
            decisions['accepted'].append(cid)
        else:
            raise ValueError('Invalid source or geometry in confirmed review result')
    return decisions


def save_record(path, row, shape, initial, confirmed, pending, *, complete):
    if complete and pending:
        raise ValueError('A submitted tile cannot have unreviewed candidates')
    actions = dispositions(initial, confirmed, pending)
    header = dict(version=1, image=row['filename'], sha256=row['sha256'], models=MODELS,
                  shape=list(map(int, shape)), complete=complete, dispositions=actions,
                  pending=[r.candidate_id for r in pending])
    arrays = {}
    for stage, results in [('initial', initial), ('confirmed', confirmed)]:
        header[stage] = []
        for i, r in enumerate(results):
            y, x, bottom, right = map(int, r.bbox)
            if not (0 <= y < bottom <= shape[0] and 0 <= x < right <= shape[1]) or r.mask.shape != (bottom-y, right-x) or not r.mask.any():
                raise ValueError('Candidate bounds or geometry invalid')
            header[stage].append(dict(bbox=[y, x, bottom, right], candidate_id=r.candidate_id,
                                      source=r.source, name=r.name, disease_type=r.disease_type,
                                      is_manual=r.is_manual, points=np.asarray(r.points).tolist(),
                                      labels=np.asarray(r.labels).tolist()))
            arrays[f'{stage}_{i}'] = np.packbits(r.mask)
    arrays['metadata'] = np.array(json.dumps(header, ensure_ascii=False))
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix='.tmp') as tmp:
        temp = Path(tmp.name)
    try:
        with temp.open('wb') as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def load_record(path, row):
    with np.load(path, allow_pickle=False) as data:
        h = json.loads(str(data['metadata'].item()))
        if (h['version'] != 1 or h['models'] != MODELS or h['image'] != row['filename'] or h['sha256'] != row['sha256']
                or not isinstance(h['complete'], bool) or (h['complete'] and h['pending'])):
            raise ValueError(f'Incompatible review record: {path}')
        height, width = h['shape']
        stages = {}
        for stage in ('initial', 'confirmed'):
            stages[stage] = []
            for i, item in enumerate(h[stage]):
                y, x, bottom, right = item['bbox']
                if not (0 <= y < bottom <= height and 0 <= x < right <= width):
                    raise ValueError(f'Invalid stored mask bounds: {path}')
                r = SegmentationResult(None, item['points'], item['labels'], name=item['name'],
                                       disease_type=item['disease_type'], is_manual=item['is_manual'], source=item['source'])
                r.candidate_id, r.bbox = item['candidate_id'], (y, x, bottom, right)
                size = (bottom-y)*(right-x)
                packed = data[f'{stage}_{i}']
                if packed.dtype != np.uint8 or packed.size != (size+7)//8:
                    raise ValueError(f'Invalid stored mask payload: {path}')
                r.mask = np.unpackbits(packed, count=size).astype(bool).reshape(bottom-y, right-x)
                r.area_pixels = int(r.mask.sum())
                if not r.area_pixels:
                    raise ValueError(f'Empty stored instance: {path}')
                stages[stage].append(r)
        originals = {r.candidate_id: r for r in stages['initial']}
        pending = [originals[cid] for cid in h['pending']]
        if h['dispositions'] != dispositions(stages['initial'], stages['confirmed'], pending):
            raise ValueError(f'Invalid review dispositions: {path}')
    return h, stages['initial'], stages['confirmed']
