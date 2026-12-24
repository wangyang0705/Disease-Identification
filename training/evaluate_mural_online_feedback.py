"""Evaluate manual corrections on new tiles before their labels are revealed."""

import argparse
import contextlib
import csv
import io
import json
import multiprocessing
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from PIL import Image

from mural_app import DEFAULT_CLASSIFIER, SAM2MuralApp
from mural_classifier_memory import CorrectionMemory, image_key
from training.evaluate_mural import file_digest
from training.evaluate_west_classifier import LABELS, metrics
from training.evaluate_west_pilot import PILOT, load_tiles
from training.finetune_mural import write_json
from training.prepare_external_repeat import PACKET


ROOT = Path('train_logs/mural_classifier_diagnosis')
OUT = ROOT / 'online_feedback'
CHECKPOINT = Path(DEFAULT_CLASSIFIER)


def online_code_hashes(*additional):
    files = (Path('mural_app.py'), Path('mural_classifier_memory.py'), Path('training/evaluate_mural_online_feedback.py'),
             *additional)
    return {path.as_posix(): file_digest(path) for path in files}


def read(path):
    return json.loads(path.read_bytes())


def application(db_path, stack):
    if Path(db_path).parent.resolve() == Path.cwd():
        raise ValueError('Evaluation requires an isolated database')
    app = SAM2MuralApp.__new__(SAM2MuralApp)
    app.cls_device = 'cuda' if torch.cuda.is_available() else 'cpu'
    app.classifier_image_key = None
    app.correction_memory = CorrectionMemory(db_path)
    stack.callback(app.correction_memory.close)
    with contextlib.redirect_stdout(io.StringIO()):
        if not app._load_disease_classifier(CHECKPOINT):
            raise ValueError(f'Could not load frozen checkpoint {CHECKPOINT}')
    return app


def overlap_groups(manifest):
    """Keep transitively overlapping crops on each original wall in one test block."""
    with manifest.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    groups = []
    for row in rows:
        name = row['filename']
        x,y,x1,y1 = (int(row[k]) for k in ('x0','y0','x1_exclusive','y1_exclusive'))
        touching = {other['filename'] for other in rows if other['source'] == row['source'] and
                    int(other['x0']) < x1 and int(other['x1_exclusive']) > x and
                    int(other['y0']) < y1 and int(other['y1_exclusive']) > y}
        group = {name} | touching
        merged = [g for g in groups if g & group]
        for previous in merged:
            groups.remove(previous)
            group.update(previous)
        groups.append(group)
    return sorted((sorted(g) for g in groups), key=lambda names:names[0])


def predict(app, rgb, mask, source, points=None, labels=None):
    app.classifier_image_key = source
    app.original_image = rgb
    with torch.inference_mode(), contextlib.redirect_stdout(io.StringIO()):
        output = app.auto_predict_disease_type(mask, points=points, labels=labels)
    if output is None:
        raise RuntimeError('Classification failed')
    return output[0]


def mask_for(obj, shape):
    mask = np.zeros(shape, dtype=bool)
    height,width = obj.mask.shape
    mask[obj.y:obj.y+height, obj.x:obj.x+width] = obj.mask
    return mask


def prequential(packet, directory, baseline, stack):
    frozen = ROOT / ('west_paired_replay.json' if packet == PILOT else 'inputs/paired_geometry.json')
    observed = read(frozen)
    tiles, refs = load_tiles(packet)
    if packet == PILOT:
        prior = {(v['image'],tuple(v['shape_indices'])):v['default_no_feedback'] for v in observed['cases']
                 if v['source'] == 'manual'}
        old_refs = observed['images']
    else:
        prior = {(v['image'],v['target']):v['reference'] for v in observed['instances']}
        old_refs = observed['reference']
    if refs != old_refs:
        raise ValueError(f'Annotation or image hash changed since baseline: {packet}')
    groups = overlap_groups(packet / 'tiles.csv')
    live = application(directory / 'stream.sqlite3',stack)
    rows, completed_updates = [], 0
    for block, names in enumerate(groups,1):
        pending = []
        for name in names:
            path = packet / 'Images' / name
            rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            source = image_key(rgb)
            for target,(ids,obj) in enumerate(tiles[path],1):
                mask = mask_for(obj, rgb.shape[:2])
                truth = LABELS[obj.name]
                static = predict(baseline,rgb,mask,source)
                if static != prior[name,tuple(ids) if packet==PILOT else target]:
                    raise ValueError(f'Frozen no-memory prediction changed: {name}, {target}')
                online = predict(live,rgb,mask,source)
                decision = live.last_classifier_decision
                if decision.source == 'exact':
                    raise ValueError(f'Duplicate sample in the new-tile evaluation: {name}, {target}')
                rows.append(dict(block=block,image=name,target=target,truth=truth,
                                 prior_corrections=completed_updates,memory_source=decision.source,
                                 support=decision.support,baseline=static,online=online))
                if online != truth:
                    pending.append((rgb,mask,truth,source))
        for rgb,mask,truth,source in pending:
            with torch.inference_mode(), contextlib.redirect_stdout(io.StringIO()):
                ok = live._learn_classifier_region(rgb,mask,truth,source)
            if not ok:
                raise ValueError(f'Explicit correction not saved in {packet}, block {block}')
            completed_updates += 1
    if len(prior)!=len(rows):
        raise ValueError('Not all benchmark instances were accounted for')
    changes = [r for r in rows if r['online']!=r['baseline']]
    return dict(tiles=len(tiles), instances=len(rows), manifest_sha256=file_digest(packet/'tiles.csv'),
                previous_baseline_report_sha256=file_digest(frozen), spatial_blocks=groups,
                corrections_after_scoring=completed_updates, changed_labels=len(changes),
                decision_sources=dict(Counter(r['memory_source'] for r in rows)),
                helped=sum(r['online']==r['truth'] for r in changes),
                harmed=sum(r['baseline']==r['truth'] for r in changes),
                changed_both_wrong=sum(r['baseline']!=r['truth'] and r['online']!=r['truth'] for r in changes),
                metrics={key:metrics(rows,key) for key in ('baseline','online')}, cases=rows)


def correction_sample():
    archive = read(ROOT/'saved_correction_replay.json')
    sample = archive['records'][0]
    for label in ('crop','mask'):
        file = sample['files'][label]
        if file_digest(Path(file['path'])) != file['sha256']:
            raise ValueError(f'Archived {label} changed')
    rgb = np.asarray(Image.open(sample['files']['crop']['path']).convert('RGB'))
    mask = np.asarray(Image.open(sample['files']['mask']['path']).convert('L')) > 0
    return rgb, mask, sample


def probe(db_path, outcome_path):
    rgb,mask,_ = correction_sample()
    with contextlib.ExitStack() as stack:
        app = application(db_path,stack)
        result = predict(app,rgb,mask,None)
        outcome_path.write_text(json.dumps(dict(label=result, source=app.last_classifier_decision.source),
                                           ensure_ascii=False),encoding='utf8')


def exact_recall(directory):
    rgb, mask, sample = correction_sample()
    database = directory/'legacy-example.sqlite3'
    truth = sample['user_corrected_to']
    with contextlib.ExitStack() as stack:
        app = application(database,stack)
        initial = predict(app,rgb,mask,None)
        if initial!=sample['current']['predictions']['no_feedback']:
            raise ValueError('Saved reference example baseline mismatch')
        with torch.inference_mode(), contextlib.redirect_stdout(io.StringIO()):
            if not app._learn_classifier_region(rgb,mask,truth,None):
                raise ValueError('Saved real correction failed to learn')
    outcome = directory/'restart.json'
    child = multiprocessing.get_context('spawn').Process(target=probe, args=(database,outcome))
    child.start()
    child.join(timeout=60)
    if child.is_alive():
        child.terminate()
        child.join()
        raise RuntimeError('Fresh process did not finish the exact-match probe')
    if child.exitcode!=0 or read(outcome)!=dict(label=truth,source='exact'):
        raise ValueError('Fresh process failed to recall manual correction')
    return dict(before=initial, after_process_restart=read(outcome)['label'], decision_source='exact', manual_class=truth,
                correction_feedback_file=sample['files']['meta']['sha256'],
                image_sha256=sample['files']['crop']['sha256'], mask_sha256=sample['files']['mask']['sha256'],
                note='Same saved RGB region and mask. No historical prompts; this exact-match test withholds source identity.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    feedback = Path('classifier_feedback.jsonl')
    previous_feedback_hash = file_digest(feedback)
    checkpoint_hash = file_digest(CHECKPOINT)
    source_hashes = online_code_hashes()
    with TemporaryDirectory(prefix='mural_feedback_eval_') as directory:
        root = Path(directory)
        cohorts = {}
        for name,packet in [('west_12',PILOT),('building_b_16',PACKET)]:
            cohort_dir = root/name
            cohort_dir.mkdir()
            with contextlib.ExitStack() as stack:
                baseline = application(cohort_dir/'never-trained.sqlite3',stack)
                cohorts[name] = prequential(packet,cohort_dir,baseline,stack)
        restart = exact_recall(root)
    if previous_feedback_hash!=file_digest(feedback) or checkpoint_hash!=file_digest(CHECKPOINT):
        raise ValueError('Live JSONL or classifier checkpoint changed during replay')
    if source_hashes != online_code_hashes():
        raise ValueError('The implementation changed during the replay; rerun on the finished version')
    args.out.mkdir(exist_ok=True,parents=True)
    report=dict(protocol='Frozen five-class GUI, first-reader reference geometry, no click adjustment. Each cohort '
                'opens empty temporary memory. Entire spatial block predicted before revealing its corrections. '
                'Only wrong online predictions get explicit reference labels. Controls use the identical GUI with '
                'permanently empty memory. Exact replay of the archived correction is separate from the new-tile '
                'metrics. This estimates a simulated sequence of edits conditional on this model, tile order, and '
                'the available labels, without writes to any live memory.',
                tile_order='Alphabetical first filename per overlap-connected block, then filename within block.',
                checkpoint_sha256=checkpoint_hash, prior_jsonl_sha256=previous_feedback_hash,
                code_sha256=source_hashes,
                cohorts=cohorts, correction_after_restart=restart)
    write_json(args.out/'evaluation.json',report)
    for name,v in cohorts.items():
        print(name,v['instances'], 'baseline/online correct', v['metrics']['baseline']['correct'],
              v['metrics']['online']['correct'], 'helped/harmed',v['helped'],v['harmed'],flush=True)
    print('Archived correction survived a fresh process',flush=True)


if __name__=='__main__':
    main()
