"""Reclassify manually corrected, saved RGB crops with both installed checkpoints."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from mural_app import DEFAULT_CLASSIFIER
from training.diagnose_classifier_replay import ROOT, Trace
from training.evaluate_mural import file_digest
from training.finetune_mural import write_json


def main():
    feedback = Path('classifier_feedback.jsonl')
    feedback_sha = file_digest(feedback)
    paths = {'current': Path(DEFAULT_CLASSIFIER), 'legacy': Path('checkpoints/disease_classifier.pth')}
    traces = {key: Trace(path) for key, path in paths.items()}
    records = []
    for item in map(json.loads, feedback.read_bytes().splitlines()):
        if not item.get('sample_paths') or not item.get('features'):
            continue
        files = {key: Path(value) for key, value in item['sample_paths'].items()}
        meta = json.loads(files['meta'].read_bytes())
        rgb = np.asarray(Image.open(files['crop']).convert('RGB'))
        mask = np.asarray(Image.open(files['mask']).convert('L')) > 0
        if (rgb.shape[:2] != mask.shape or int(mask.sum()) != item['area_pixels'] or
                int(mask.sum()) != meta['area_pixels'] or meta['correct_type'] != item['new_type']):
            raise ValueError('Saved correction does not match original record')
        record = dict(time=item['time'], user_corrected_from=item['old_type'], user_corrected_to=item['new_type'],
                      bbox=meta['bbox'], crop_bbox=meta['crop_bbox'], area_pixels=int(mask.sum()),
                      files={key: dict(path=path.as_posix(), sha256=file_digest(path)) for key, path in files.items()})
        for key, trace in traces.items():
            trace.app.original_image = rgb
            features = trace.app.extract_classifier_feedback_features(mask)
            error = np.abs(np.asarray(features) - item['features']).max()
            if error > 1e-6:
                raise ValueError(f'Reconstructed shape or RGB differs from correction: {files["meta"]}')
            labels, _ = trace.prediction(mask, None, None)
            distributions = {'cnn': trace.raw, 'no_feedback': trace.before, 'feedback': trace.after}
            record[key] = dict(predictions=labels, maximum_feature_error=float(error),
                               probs={stage: {trace.app.idx_to_class[i]: float(v) for i,v in enumerate(values)}
                                      for stage, values in distributions.items()})
        records.append(record)
    if file_digest(feedback) != feedback_sha:
        raise RuntimeError('Feedback file changed during replay')
    ROOT.mkdir(parents=True, exist_ok=True)
    write_json(ROOT / 'saved_correction_replay.json', dict(
        feedback_sha256=feedback_sha,
        scope='Saved RGB crops and binary masks recorded after a user correction. Historical click positions '
              'were not saved; no click-line boost applied. The 16px context includes all pixels needed for '
              'the GUI classifier 10px crop and the feedback features. User-selected cases, not population accuracy.',
        checkpoints={key:dict(path=p.as_posix(),sha256=file_digest(p),classes=traces[key].app.cls_class_to_idx)
                     for key,p in paths.items()}, records=records))


if __name__ == '__main__':
    main()
