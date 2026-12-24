"""Post-hoc native U-Net probability threshold sensitivity on east validation and B16."""

from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from mural_auto_segmenter import DEFAULT_CHECKPOINT, MuralAutoSegmenter, probability_regions
from training.diagnose_mural_cracks import ARCHIVE, OUT
from training.evaluate_auto_workflow import Region, components, iou_matrix, match, read_cohort, write_csv
from training.evaluate_external_repeat import PACKET, RESULTS, SavedMask, inputs, read, save, validate_run
from training.evaluate_mural import file_digest
from training.train_mural_auto import THRESHOLDS


@torch.inference_mode()
def main():
    cv2.setNumThreads(2)
    east_file = ARCHIVE/'unet/seed_42/east_val.json'
    east_archive = read(east_file)
    frozen = RESULTS/'unet/seed_42'
    metadata = validate_run(frozen, inputs())
    train_metrics = DEFAULT_CHECKPOINT.with_name('metrics.json')
    train = read(train_metrics)
    digest = file_digest(DEFAULT_CHECKPOINT)
    if (digest != metadata['checkpoint_sha256'] or digest != east_archive['metadata']['checkpoint_sha256']
            or train['thresholds'] != THRESHOLDS.tolist() or train['seed'] != 42
            or read(RESULTS/'selection.json')['runs']['unet/42'] != file_digest(frozen/'freeze.json')):
        raise ValueError('Unexpected threshold grid or frozen checkpoint')
    model = MuralAutoSegmenter()
    if model.threshold not in THRESHOLDS.tolist():
        raise ValueError('Deployed threshold missing from training grid')
    archived_rows = {r['image']:r['auto'] for r in east_archive['tiles']}
    summary, crack_rows = [], []
    hash_files = [DEFAULT_CHECKPOINT,train_metrics,east_file,frozen/'freeze.json',frozen/'scored.json',RESULTS/'selection.json']
    for cohort, source in [('east_val','east_val'),('prospective_16','batch')]:
        tiles, refs, manifest = read_cohort(source, PACKET if source=='batch' else None)
        hash_files.append(manifest)
        expected = east_archive['metadata']['images'] if source=='east_val' else read(frozen/'scored.json')['reference_digests']
        if refs != expected:
            raise ValueError(f'Unexpected references for cohort {cohort}')
        totals = [Counter() for _ in THRESHOLDS]
        for path, entries in tiles.items():
            image = cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
            values = np.empty(image.shape[:2], dtype=np.float32)
            for region, probabilities in probability_regions(model.model,image,model.device):
                values[region] = probabilities
            targets, cracks = [], []
            truth = np.zeros(values.shape,bool)
            for i, (_, ref) in enumerate(entries):
                region = Region(ref.x,ref.y,ref.mask.astype(bool),int(np.count_nonzero(ref.mask)))
                targets.append(region)
                region.paste(truth)
                if ref.name == 'crack':
                    cracks.append(i)
            for j, threshold in enumerate(THRESHOLDS):
                binary = values >= threshold
                preds = components(binary)
                scores = iou_matrix(targets,preds)
                matches = match(scores,.5)
                best = [float(scores[i].max(initial=0)) for i in cracks]
                for i, best_iou in zip(cracks,best):
                    crack_rows.append(dict(cohort=cohort,image=path.name,target=i+1,
                                           threshold=round(float(threshold),1),best_iou=best_iou,matched_50=i in matches))
                intersect = int(np.count_nonzero(binary & truth))
                nums = dict(images=1,pixels=int(binary.size),gt_pixels=int(truth.sum()),pred_pixels=int(binary.sum()),
                            intersection=intersect, predictions=len(preds),targets=len(targets),tp50=len(matches),
                            cracks=len(cracks),crack_tp50=sum(i in matches for i in cracks),pixel_fp=int(binary.sum())-intersect)
                if float(threshold)==model.threshold:
                    if cohort=='prospective_16':
                        if not np.array_equal(binary,SavedMask(frozen/path.name).predict(image)):
                            raise ValueError(f'Frozen mask differs on {path}')
                    elif any(nums[k]!=archived_rows[path.as_posix()][k] for k in ('gt_pixels','pred_pixels','intersection','predictions','tp50')):
                        raise ValueError(f'Archived validation counts differ on {path}')
                totals[j].update(nums)
        for threshold, result in zip(THRESHOLDS,totals):
            label = round(float(threshold),1)
            best = [r['best_iou'] for r in crack_rows if r['cohort']==cohort and r['threshold']==label]
            summary.append(dict(cohort=cohort,threshold=label,**result,recall50=result['tp50']/result['targets'],
                                crack_recall50=result['crack_tp50']/result['cracks'],max_crack_best_iou=max(best),
                                fp_over_all_pixels=result['pixel_fp']/result['pixels'],
                                fp_over_background_pixels=result['pixel_fp']/(result['pixels']-result['gt_pixels'])))
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT/'thresholds.csv',summary)
    write_csv(OUT/'thresholds_per_crack.csv',crack_rows)
    save(OUT/'thresholds.json',dict(protocol='Descriptive post-hoc sweep; checkpoint, weights and default inference unchanged. '
         'Native U-Net probabilities, original eight float32 training thresholds. At each threshold, class-agnostic '
         'one-to-one matching across all damage instances at IoU >= .50. FP area denotes predicted damage pixels '
         'outside the reference damage union. B16 masks at deployed threshold checked pixel-for-pixel against '
         'pre-label freeze; east validation checked per-tile prediction, reference, intersection, TP and component counts.',
         metadata_sha256={str(p):file_digest(p) for p in hash_files},deployed_threshold=model.threshold,
         cohort_results=summary))
    print(f'{len(summary)} threshold/cohort rows; {len(crack_rows)} per-crack/threshold rows',flush=True)


if __name__=='__main__':
    main()
