"""Score the frozen automatic and operator-submitted masks on paired reference tiles."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

from training.evaluate_auto_workflow import (REPORT_THRESHOLDS, Region, append_pairs, iou_matrix, match,
                                            stage_metrics, summarize)
from training.evaluate_west_pilot import load_tiles
from training.mural_field_records import MODELS, OUTPUT, PACKET, ROOT, digest, load_packet, load_record, record_path


def evaluate(packet, reference, key, reviews):
    rows = load_packet(packet)
    mapping = json.loads(key.read_bytes())
    names = {row['filename'] for row in rows}
    if set(mapping) != names or len(set(mapping.values())) != len(rows):
        raise ValueError('Operator/reference mapping must be one-to-one')
    with (reference / 'tiles.csv').open(encoding='utf-8-sig', newline='') as stream:
        refrows = {r['filename']: r for r in csv.DictReader(stream)}
    states, known_shapes, ready_refs = {}, {}, 0
    for row in rows:
        name = row['filename']
        refname = mapping[name]
        if Path(refname).name != refname or refname not in refrows:
            raise ValueError(f'Unregistered reference for {name}')
        image = reference / 'Images' / refname
        if digest(image) != row['sha256'] or refrows[refname]['sha256'] != row['sha256']:
            raise ValueError(f'Operator and reference image checksums differ for {name}')
        with Image.open(image) as im:
            known_shapes[name] = [im.height, im.width]
        ready_refs += int(image.with_suffix('.json').is_file())
        record = record_path(reviews, name)
        if record.exists():
            state = load_record(record, row)
            if state[0]['shape'] != known_shapes[name]:
                raise ValueError(f'Review image dimensions differ for {name}')
            if state[0]['complete']:
                states[name] = state
    progress = dict(expected=len(rows), reviews_submitted=len(states), paired_reference_files=ready_refs)
    if ready_refs != len(rows) or len(states) != len(rows):
        return dict(status='awaiting_human_input', progress=progress)

    gt, files = load_tiles(reference, selected_names=mapping.values())
    tiles, instances, counts = [], [], Counter()
    for row in rows:
        name = row['filename']
        image = reference / 'Images' / mapping[name]
        header, initial, confirmed = states[name]
        entries = gt[image]
        union = np.zeros(header['shape'], dtype=bool)
        targets = []
        records = []
        for i, (shape_ids, sample) in enumerate(entries, 1):
            mask = sample.mask.astype(bool)
            target = Region(sample.x, sample.y, mask, int(mask.sum()))
            target.paste(union)
            targets.append(target)
            records.append(dict(image=name, target=i, annotation_shape_indices=shape_ids, label=sample.name))
        actions = {kind: len(ids) for kind, ids in header['dispositions'].items()}
        counts.update(actions)
        tile = dict(image=name, instances=len(targets), pixels=int(union.size), dispositions=actions,
                    sha256=dict(reference=files[image.name], review=digest(record_path(reviews, name))))
        for stage, results in [('auto', initial), ('reviewed', confirmed)]:
            preds = [Region(r.bbox[1], r.bbox[0], r.mask, r.area_pixels) for r in results]
            scores = iou_matrix(targets, preds)
            pairs = {t: match(scores, t) for t in REPORT_THRESHOLDS}
            tile[stage] = stage_metrics(union, preds, pairs)
            for i, record in enumerate(records):
                append_pairs(record, stage, i, pairs, scores)
        tiles.append(tile)
        instances.extend(records)
    summary = {stage: summarize(tiles, instances, stage) for stage in ('auto', 'reviewed')}
    return dict(status='complete', protocol='Paired, whole-tile human field review, no timing; geometry scored class-agnostically.',
                progress=progress, checkpoints=MODELS, dispositions=dict(counts), summary=summary, tiles=tiles, targets=instances)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet', type=Path, default=PACKET)
    parser.add_argument('--reference', type=Path, default=ROOT / 'mural_dataset_external/141122-0144_fixed_03')
    parser.add_argument('--key', type=Path, default=OUTPUT.parent / 'operator_reference_key.json')
    parser.add_argument('--reviews', type=Path, default=OUTPUT)
    parser.add_argument('--out', type=Path, default=OUTPUT.parent / 'operator_field_metrics.json')
    args = parser.parse_args()
    result = evaluate(args.packet, args.reference, args.key, args.reviews)
    print(json.dumps({'status': result['status'], **result['progress']}, indent=2))
    if result['status'] == 'complete':
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=args.out.parent, delete=False) as tmp:
            name = Path(tmp.name)
        try:
            name.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
            os.replace(name, args.out)
        finally:
            name.unlink(missing_ok=True)
        print(args.out)


if __name__ == '__main__':
    main()
