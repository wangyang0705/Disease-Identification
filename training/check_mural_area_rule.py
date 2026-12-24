"""Replay the existing east-selected area cutoff on B16; trace B8 operator actions by size."""

import csv
from pathlib import Path

import cv2
import numpy as np

from training.evaluate_auto_area_filter import OUT as AREA_RUN, AreaFilteredDraft
from training.evaluate_auto_workflow import evaluate_tile, write_csv
from training.evaluate_external_repeat import PACKET, RESULTS, SavedMask, inputs, read, save, validate_run
from training.evaluate_mural import file_digest
from training.evaluate_mural_multiseed import summarize_tiles
from training.evaluate_west_pilot import load_tiles
from training.mural_field_records import OUTPUT as REVIEW_RUN, PACKET as REVIEW_PACKET, load_packet, load_record, record_path


OUT = Path('train_logs/mural_error_analysis')
BASELINE = RESULTS / 'sam-proposals/seed_42'


def paired_review(min_area, by_name):
    metrics_path = REVIEW_RUN.parent/'operator_field_metrics.json'
    metrics = read(metrics_path)
    key = read(REVIEW_RUN.parent/'operator_reference_key.json')
    tiles = {tile['image']: tile for tile in metrics['tiles']}
    target_rows = metrics['targets']
    result = []
    for row in load_packet(REVIEW_PACKET):
        name = row['filename']
        path = record_path(REVIEW_RUN, name)
        tile = tiles[name]
        if file_digest(path) != tile['sha256']['review'] or tile['sha256']['reference'] != by_name[key[name]]:
            raise ValueError(f'Review or reference changed: {name}')
        header, initial, confirmed = load_record(path, row)
        if not header['complete'] or any(header['dispositions']['replaced']):
            raise ValueError(f'Expected the original completed review batch: {name}')
        matched = {r['reviewed_50']['component'] for r in target_rows if r['image']==name and r['reviewed_50']}
        for size, small in [('under_cutoff',True), ('at_least_cutoff',False)]:
            initial_count = sum((r.area_pixels < min_area) == small for r in initial)
            retained = [i for i,r in enumerate(confirmed, 1) if r.source=='automatic' and (r.area_pixels < min_area)==small]
            result.append(dict(image=name, area_group=size, initial=initial_count, accepted=len(retained),
                               removed=initial_count-len(retained), accepted_matched50=len(set(retained)&matched)))
    return result


def main():
    rows = inputs()
    validate_run(BASELINE, rows)
    tiles, references = load_tiles(PACKET)
    if references != read(BASELINE/'scored.json')['reference_digests']:
        raise ValueError('References differ from the original scoring batch')
    with (RESULTS/'per_tile.csv').open(encoding='utf-8-sig', newline='') as stream:
        published = {Path(r['image']).name:r for r in csv.DictReader(stream)
                     if r['method']=='sam-proposals' and r['seed']=='42'}
    selection = AREA_RUN/'selection.json'
    cutoff = int(read(selection)['selected_min_pixels'])
    stages = {1: [], cutoff: []}
    changes = []
    for path, entries in tiles.items():
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        original = SavedMask(BASELINE/path.name).predict(rgb)
        model = AreaFilteredDraft(original)
        for area, group in stages.items():
            model.threshold = area
            tile, targets = evaluate_tile(path,entries,model,None)
            group.append(tile)
            s = tile['auto']
            if area == 1 and any(s[k]!=int(published[path.name][k]) for k in
                                 ('predictions','pred_pixels','intersection','union','tp50','tp70')):
                raise ValueError(f'Published baseline differs: {path.name}')
            changes.append(dict(image=path.name, min_area=area, candidates=s['predictions'],
                                fp_pixels=s['pred_pixels']-s['intersection'], tp50=s['tp50'], tp70=s['tp70'],
                                crack_tp50=sum(t['auto_50'] is not None for t in targets if t['label']=='crack')))
    OUT.mkdir(parents=True,exist_ok=True)
    review_rows = paired_review(cutoff,references)
    write_csv(OUT/'review_dispositions_by_area.csv',review_rows)
    write_csv(OUT/'area_rule_by_tile.csv',changes)
    save(OUT/'area_rule.json',dict(area_threshold=cutoff, selection_sha256=file_digest(selection),
         baseline_freeze_sha256=file_digest(BASELINE/'freeze.json'), items=references,
         results={area:summarize_tiles(tiles) for area,tiles in stages.items()},
         observed_review_by_area={group:{k:sum(r[k] for r in review_rows if r['area_group']==group)
                                        for k in ('initial','accepted','removed','accepted_matched50')}
                                  for group in ('under_cutoff','at_least_cutoff')},
         interpretation='Area threshold selected on A east validation before B16. B16 is a secondary replay. '
                        'Review dispositions describe actual unfiltered review records on a subset of B16; '
                        'the operator was not observed reviewing a size-filtered interface.'))


if __name__ == '__main__':
    main()
