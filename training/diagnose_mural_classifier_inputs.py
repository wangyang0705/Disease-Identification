"""Compare the five-class classifier on paired geometry from building B, with feedback off."""

import contextlib
import csv
import io
from pathlib import Path

import cv2
import numpy as np
import torch

from segmentation_result import SegmentationResult
from training.evaluate_auto_workflow import Region, components, iou_matrix, match
from training.evaluate_external_repeat import PACKET, RESULTS, SavedMask, inputs, read, save, validate_run
from training.evaluate_mural import file_digest
from training.evaluate_west_classifier import LABELS, classify, metrics
from training.evaluate_west_pilot import load_tiles
from training.mural_field_records import OUTPUT as REVIEWS, PACKET as FIELD, load_packet, load_record, record_path
from training.run_mural_field_review import FieldReview


OUT = Path('train_logs/mural_classifier_diagnosis/inputs')
CKPT = Path('train_logs/east_classifier_v1/disease_classifier.pth')


def component_class(app, region):
    with contextlib.redirect_stdout(io.StringIO()):
        prediction = app._classify_component(region)
    if prediction is None:
        raise ValueError('GUI classifier returned an empty prediction for a nonempty mask')
    return prediction[0]


def full(region, shape):
    binary = np.zeros(shape, dtype=bool)
    y, x, bottom, right = region.bbox
    binary[y:bottom, x:right] = region.mask
    return binary


def group(rows, cols):
    if not rows:
        return dict(n=0)
    return dict(n=len(rows), **{c:metrics(rows,c) for c in cols})


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    frozen = RESULTS/'sam-proposals/seed_42'
    validate_run(frozen, inputs())
    tiles, references = load_tiles(PACKET)
    if references != read(frozen/'scored.json')['reference_digests']:
        raise ValueError('B16 references no longer match the native scoring archive')
    ckpt_sha = file_digest(CKPT)
    if ckpt_sha != read(CKPT.with_name('metrics.json'))['checkpoint_sha256']:
        raise ValueError('Classifier no longer matches archived five-class training checkpoint')
    app = FieldReview.__new__(FieldReview)
    app.cls_device = 'cpu'
    app._load_disease_classifier(CKPT)
    if app.cls_model is None:
        raise ValueError('Failed classifier initialization')
    archive = read(REVIEWS.parent/'operator_field_metrics.json')
    if archive['status'] != 'complete':
        raise ValueError('Expected complete operator archive')
    field_key = read(REVIEWS.parent/'operator_reference_key.json')
    key = {mapped:blind for blind,mapped in field_key.items()}
    field_paths = {r['filename']:r for r in load_packet(FIELD)}
    field_tiles = {r['image']:r for r in archive['tiles']}
    field_targets = {(r['image'],r['target']):r for r in archive['targets']}
    with (RESULTS/'per_tile.csv').open(encoding='utf-8-sig',newline='') as stream:
        published = {Path(r['image']).name:r for r in csv.DictReader(stream)
                     if (r['method'],r['seed'])==('sam-proposals','42')}
    rows = []
    stored = dict(confirmed=0, initial=0, initial_with_label=0)
    for path, entries in tiles.items():
        app.original_image = cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
        shape = app.original_image.shape[:2]
        regions = components(SavedMask(frozen/path.name).predict(app.original_image))
        truths = [Region(s.x,s.y,s.mask.astype(bool),int(s.mask.sum())) for _,s in entries]
        ious = iou_matrix(truths,regions)
        pairs = match(ious,.50)
        score = published[path.name]
        if len(regions)!=int(score['predictions']) or len(pairs)!=int(score['tp50']) or len(entries)!=int(score['targets']):
            raise ValueError('B16 native evaluation parity failed')
        blind = key.get(path.name)
        if blind:
            record = record_path(REVIEWS,blind)
            field_tile = field_tiles[blind]
            if (file_digest(record) != field_tile['sha256']['review'] or references[path.name] != field_tile['sha256']['reference']
                    or field_paths[blind]['sha256'] != references[path.name]['png']):
                raise ValueError('B8 archive, tile or label changed')
            header, initial, confirmed = load_record(record,field_paths[blind])
            if not header['complete']:
                raise ValueError('Incomplete field record')
            stored['initial'] += len(initial)
            stored['confirmed'] += len(confirmed)
            stored['initial_with_label'] += sum(bool(r.disease_type) for r in initial)
        for idx, (ids, sample) in enumerate(entries):
            reference = np.zeros(shape, dtype=bool)
            truths[idx].paste(reference)
            row = dict(image=path.name, operator=blind, target=idx+1, truth=LABELS[sample.name],
                       reference=classify(app,reference), auto=None, reviewed_mask=None,
                       reviewed_prompt=None, stored_label=None, automatic_iou=None, reviewed_iou=None)
            if idx in pairs:
                j = pairs[idx]
                auto_mask = np.zeros(shape,dtype=bool)
                regions[j].paste(auto_mask)
                row['automatic_iou'] = float(ious[idx,j])
                row['auto'] = component_class(app,SegmentationResult(auto_mask,[],[],source='automatic'))
            if blind:
                target = field_targets[blind,idx+1]
                if target['label']!=sample.name or target['annotation_shape_indices']!=ids:
                    raise ValueError('Field target identity differs')
                if (target['auto_50'] is None) != (idx not in pairs):
                    raise ValueError('Field baseline match differs')
                if target['auto_50']:
                    initial_row = initial[target['auto_50']['component']-1]
                    if not np.array_equal(full(initial_row,shape),auto_mask):
                        raise ValueError('Accepted input pairing differs between field and native archives')
                if target['reviewed_50']:
                    match_record = target['reviewed_50']
                    result = confirmed[match_record['component']-1]
                    mask = full(result,shape)
                    observed_iou = np.count_nonzero(mask & reference)/np.count_nonzero(mask | reference)
                    if abs(observed_iou-match_record['iou'])>1e-12:
                        raise ValueError('Reviewed mask pair differs from reference archive')
                    row.update(reviewed_iou=observed_iou, reviewed_source=result.source, reviewed_mask=classify(app,mask),
                               stored_label=result.disease_type)
                    if result.source=='automatic':
                        row['reviewed_prompt'] = component_class(app,result)
                    else:
                        row['reviewed_prompt'] = classify(app,mask,result.points,result.labels)
            rows.append(row)

    auto = [r for r in rows if r['auto'] is not None]
    b8 = [r for r in rows if r['operator'] is not None]
    reviewed = [r for r in b8 if r['reviewed_mask'] is not None]
    both = [r for r in reviewed if r['auto'] is not None]
    groups = dict(b16_reference=group(rows,['reference']), b16_auto_matched=group(auto,['reference','auto']),
                  b8_reference=group(b8,['reference']), b8_reviewed_matched=group(reviewed,['reference','reviewed_mask','reviewed_prompt']),
                  b8_both_matched=group(both,['reference','auto','reviewed_mask','reviewed_prompt']))
    present = [r for r in reviewed if r['stored_label'] in LABELS.values()]
    stored.update(matched_reviewed=len(reviewed), matched_with_valid_stored_class=len(present),
                  matched_stored_correct=sum(r['stored_label']==r['truth'] for r in present),
                  matched_stored_equals_replay=sum(r['stored_label']==r['reviewed_prompt'] for r in present))
    out = dict(classifier=str(CKPT), sha256=ckpt_sha, gui_evaluation_sha256=file_digest(Path('mural_app.py')),
               field_metrics_sha256=file_digest(REVIEWS.parent/'operator_field_metrics.json'), reference=references,
               matching='Class-agnostic one-to-one IoU >= .50; B8 is a subset of B16.',
               inputs='Fixed five-class ResNet18 with GUI ten-pixel margin, crop/resize and visual support; '
                      'no learned feedback; reference and geometry-only masks use no points; reviewed_prompt uses stored prompts '
                      'and the relevant GUI entry point. Stored operator class is a final editable value, not raw inference.',
               groups=groups, stored=stored, instances=rows)
    OUT.mkdir(exist_ok=True,parents=True)
    save(OUT/'paired_geometry.json',out)
    for name,g in groups.items():
        print(name,g['n'],{c:(m['correct'],round(m['macro_f1'],4)) for c,m in g.items() if c!='n'})
    print(stored)


if __name__ == '__main__':
    main()
