"""Replay explicit corrections on a second outline of the same mural image and lesion."""

import contextlib
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

from mural_classifier_memory import CorrectionMemory, MIN_OVERLAP_PERCENT, image_key
from training.compare_mural_reader_references import KEY, PACKET as READERS
from training.evaluate_auto_workflow import Corrector, SAM_WEIGHTS
from training.evaluate_mural import file_digest
from training.evaluate_mural_online_feedback import CHECKPOINT, OUT, application, mask_for, online_code_hashes, predict, read
from training.evaluate_mural_readers import evaluate as compare_readers
from training.evaluate_west_classifier import LABELS
from training.evaluate_west_pilot import ARCHIVED_CONTROLS, PILOT, load_tiles
from training.finetune_mural import write_json
from training.prepare_external_repeat import PACKET as BUILDING_B


MIN_OVERLAP_IOU = MIN_OVERLAP_PERCENT / 100


def iou(a, b):
    common = np.count_nonzero(a & b)
    return common / (np.count_nonzero(a) + np.count_nonzero(b) - common)


def reference_masks(entries, shape):
    return {tuple(ids): (mask_for(obj, shape), LABELS[obj.name]) for ids, obj in entries}


def reader_tiles():
    agreement = KEY.with_name('second_reader_agreement.json')
    published = read(agreement)
    if compare_readers(READERS, KEY) != published:
        raise ValueError('Reader hashes, source wall, spatial pairing or summary changed')
    blind, _ = load_tiles(READERS)
    known = {}
    for folder in (PILOT, ARCHIVED_CONTROLS):
        tiles, _ = load_tiles(folder, archived_controls=(folder == ARCHIVED_CONTROLS))
        known.update(tiles)
    for case in published['cases']:
        path = Path(case['first_image'])
        blind_image = READERS / 'Images' / case['blind_image']
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        first = reference_masks(known[path], rgb.shape[:2])
        pairs = {tuple(p['b_shape_indices']): p for p in case['comparisons']['all_damage_class_agnostic']['pairs']}
        queries = []
        for key, (mask, other_label) in reference_masks(blind[blind_image], rgb.shape[:2]).items():
            pair = pairs.get(key)
            first_key = tuple(pair['a_shape_indices']) if pair else None
            if pair and abs(iou(first[first_key][0], mask) - pair['iou']) > 1e-12:
                raise ValueError('Rasterized masks disagree with the frozen independent-reader pairing')
            queries.append(dict(key=key, mask=mask, first_key=first_key, other_label=other_label))
        yield path.name, rgb, first, queries


def sam_tiles():
    tiles, inputs = load_tiles(BUILDING_B)
    historical = read(OUT.parent / 'inputs/paired_geometry.json')
    if historical['reference'] != inputs:
        raise ValueError('B16 annotations or source images changed')
    corrector = Corrector()
    for path, entries in tiles.items():
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        first = reference_masks(entries, rgb.shape[:2])
        queries = []
        if entries:
            corrector.set_image(rgb)
        for ids, obj in entries:
            _, points, labels = obj.tensors(3, False)
            mask = corrector.predict(points, labels)
            key = tuple(ids)
            queries.append(dict(key=key, first_key=key, mask=mask, points=points, labels=labels))
        yield path.name, rgb, first, queries


def replay_tile(app, database, rgb, first, queries):
    source = image_key(rgb)
    base_memory = app.correction_memory
    corrected = {}
    before = {}
    for key, (mask, truth) in first.items():
        if predict(app, rgb, mask, source) != truth:
            corrected[key] = (mask, truth)
    for query in queries:
        if query['mask'].any():
            before[query['key']] = predict(app, rgb, query['mask'], source, query.get('points'), query.get('labels'))
    app.correction_memory = CorrectionMemory(database)
    rows = []
    try:
        for mask, truth in corrected.values():
            if not app._learn_classifier_region(rgb, mask, truth, source):
                raise ValueError('Could not record correction on the reference outline')
        for query in queries:
            key, first_key, mask = query['key'], query['first_key'], query['mask']
            base = before.get(key)
            truth = first[first_key][1] if first_key else None
            paired_iou = iou(first[first_key][0], mask) if first_key else None
            after = trigger = None
            if base is not None:
                after = predict(app, rgb, mask, source, query.get('points'), query.get('labels'))
                trigger = app.last_classifier_decision.source
            eligible = {label for saved, label in corrected.values() if iou(saved, mask) >= MIN_OVERLAP_IOU}
            if trigger == 'overlap' and eligible != {after}:
                raise AssertionError('An overlap decision lacks unambiguous high-IoU human labels')
            if len(eligible) == 1 and (trigger not in ('exact', 'overlap') or after not in eligible):
                raise AssertionError('Did not recover the saved class for an unambiguous high-overlap correction')
            rows.append(dict(query=key, reference=first_key, truth=truth, query_reader_label=query.get('other_label'),
                             reference_previously_corrected=first_key in corrected, iou=paired_iou,
                             baseline=base, online=after, decision_source=trigger))
    finally:
        app.correction_memory.close()
        app.correction_memory = base_memory
    return dict(reference_count=len(first), corrected_count=len(corrected), rows=rows)


def summary(tiles):
    rows = [row for t in tiles.values() for row in t['rows']]
    paired = [r for r in rows if r['truth'] is not None]
    changed = [r for r in paired if r['baseline'] != r['online']]
    double_read = [r for r in paired if r['query_reader_label'] is not None]
    consensus = [r for r in double_read if r['query_reader_label'] == r['truth']]
    return dict(
        tiles=len(tiles), first_reader_instances=sum(t['reference_count'] for t in tiles.values()),
        corrected_first_reader_instances=sum(t['corrected_count'] for t in tiles.values()), query_contours=len(rows),
        queries_with_empty_mask=sum(r['baseline'] is None for r in rows), paired=len(paired),
        paired_to_previously_corrected=sum(r['reference_previously_corrected'] for r in paired),
        paired_previously_corrected_iou_at_threshold=sum(r['reference_previously_corrected'] and
                                                        r['iou'] >= MIN_OVERLAP_IOU for r in paired),
        baseline_correct_on_paired=sum(r['baseline'] == r['truth'] for r in paired),
        online_correct_on_paired=sum(r['online'] == r['truth'] for r in paired),
        corrected_previously_wrong=sum(r['online'] == r['truth'] for r in changed),
        newly_incorrect=sum(r['baseline'] == r['truth'] for r in changed),
        paired_label_disagreements=sum(r['query_reader_label'] is not None and
                                       r['query_reader_label'] != r['truth'] for r in paired),
        independent_reader_sensitivity=dict(
            double_read=len(double_read), agreed=len(consensus),
            baseline_correct_by_second_reader=sum(r['baseline'] == r['query_reader_label'] for r in double_read),
            online_correct_by_second_reader=sum(r['online'] == r['query_reader_label'] for r in double_read),
            baseline_correct_by_both=sum(r['baseline'] == r['truth'] for r in consensus),
            online_correct_by_both=sum(r['online'] == r['truth'] for r in consensus),
        ) if double_read else None,
        exact_decisions=sum(r['decision_source'] == 'exact' for r in rows),
        overlap_decisions=sum(r['decision_source'] == 'overlap' for r in rows),
        triggered_on_unpaired=sum(r['truth'] is None and r['decision_source'] in ('overlap', 'exact') for r in rows),
    )


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    groups = {}
    script = Path('training/evaluate_mural_redrawn_feedback.py')
    source_hashes = online_code_hashes(script)
    with TemporaryDirectory(prefix='mural_redraw_') as tmp, contextlib.ExitStack() as stack:
        directory = Path(tmp)
        app = application(directory / 'empty.sqlite3', stack)
        for name, iterator in [('independent_readers', reader_tiles()), ('building_b_sam3', sam_tiles())]:
            tiles = {}
            for image, rgb, first, queries in iterator:
                tiles[image] = replay_tile(app, directory / f'{name}_{image}.sqlite3', rgb, first, queries)
            groups[name] = dict(summary=summary(tiles), cases=tiles)
    if source_hashes != online_code_hashes(script):
        raise ValueError('The implementation changed during the replay; rerun on the finished version')
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / 'same_region_redraw.json', dict(
        protocol='Cold-start temporary memory for each tile. Predict all original first-reader contours and teach '
                 'only its explicit, simulated corrections to the primary reader label. Revisit the same pixels '
                 'with different contours. No second-contour label enters memory. Scores use the first reader, '
                 'including reader disagreements. This is repeated-region recognition, never new-lesion transfer.',
        independent_readers='All six west blind-reader tiles, including healthy. First and second readers '
                            'independently drew polygons. Use the frozen class-agnostic, one-to-one IoU >= 0.50 '
                            'matches to define corresponding lesions. Count unmatched second-reader triggers separately.',
        sam3='All 16 Building B tiles. Three deterministic, reference-derived prompts for every annotated target '
             'using the deployed interactive SAM 2 segmentation workflow. A target is paired by construction; '
             'keep low-IoU and empty predictions in the denominator. These are simulated prompts. The queried '
             'classifier receives the same points, labels, and mask as in the GUI.',
        same_source_minimum_iou=MIN_OVERLAP_IOU, input_sha256={
            str(p): file_digest(p) for p in (KEY, KEY.with_name('second_reader_agreement.json'), BUILDING_B / 'tiles.csv',
                                            OUT.parent / 'inputs/paired_geometry.json', CHECKPOINT, SAM_WEIGHTS)},
        code_sha256=source_hashes,
        groups=groups,
    ))
    for name, group in groups.items():
        print(name, group['summary'], flush=True)


if __name__ == '__main__':
    main()
