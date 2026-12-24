"""Replay an added background click on real mural instances with identical prompts."""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from training.evaluate_auto_workflow import SAM_WEIGHTS, read_cohort
from training.evaluate_mural import file_digest, load_segmenter
from training.finetune_mural import write_json
from training.prepare_external_repeat import PACKET


OUT = Path("train_logs/mural_negative_clicks")
DISK_RADIUS = 15


def cases(cohort):
    tiles, files, manifest = read_cohort("east_val" if cohort == "east" else "batch", PACKET)
    selected = defaultdict(list)
    for path, entries in tiles.items():
        for index, (_, obj) in enumerate(entries, 1):
            selected[obj.name].append((path, index, obj))
    groups = defaultdict(list)
    for candidates in selected.values():
        if cohort == "east":
            def key(row):
                return hashlib.sha256(f"{row[0].as_posix()}:{row[1]}".encode()).digest()
            candidates = sorted(candidates, key=key)[:6]
        for path, index, obj in candidates:
            groups[path].append((index, obj))
    hashes = {p.as_posix(): files[p.as_posix() if cohort == "east" else p.name] for p in groups}
    return groups, hashes, manifest, len(tiles)


def frozen_predict(segmenter, shape, pts, labels):
    masks, _, _ = segmenter.predictor.predict(np.asarray(pts), np.asarray(labels), multimask_output=False)
    return segmenter.postprocess_point_mask(masks[0], shape, pts, labels)


def error_point(error):
    if not error.any():
        return None
    d = cv2.distanceTransform(np.pad(error.astype("uint8"), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(d.argmax()), d.shape)
    return int(x), int(y)


def background_control(prior, target, suggested):
    if suggested:
        x, y = suggested
        if not prior[y, x] and not target[y, x]:
            return suggested
    # Pick a true-background pixel close to the current boundary, when available.
    occupied = (prior | target).astype("uint8")
    rim = cv2.dilate(occupied, np.ones((7, 7), np.uint8)).astype(bool) & ~occupied.astype(bool)
    ys, xs = np.nonzero(rim)
    return (int(xs[len(xs)//2]), int(ys[len(ys)//2])) if len(xs) else None


def scores(mask, target, prior, positives, neg=None):
    if mask is None or mask.dtype != np.bool_ or mask.shape != target.shape:
        raise ValueError("Expected an original-resolution binary prediction")
    tp = int(np.count_nonzero(mask & target))
    fp = int(np.count_nonzero(mask & ~target))
    previous_tp = int(np.count_nonzero(prior & target))
    target_area = np.count_nonzero(target)
    item = dict(iou=tp / (target_area + fp), dice=2 * tp / (target_area + tp + fp),
                false_positive_pixels=fp, lost_true_pixels=int(np.count_nonzero(prior & target & ~mask)),
                previous_true_pixels=previous_tp, all_positives_inside=all(bool(mask[y, x]) for x, y in positives))
    if neg is not None:
        x, y = neg
        yy, xx = np.ogrid[:target.shape[0], :target.shape[1]]
        local_error = ((xx-x)**2 + (yy-y)**2 <= DISK_RADIUS**2) & prior & ~target
        item.update(negative_excluded=not bool(mask[y, x]), local_fp_total=int(local_error.sum()),
                    local_fp_removed=int(np.count_nonzero(local_error & ~mask)))
    return item


def summarize(rows, compare):
    result = {}
    for count in (1, 2):
        group = [r for r in rows if r["positive_count"] == count]
        eligible = [r for r in group if r["error_point"] is not None]
        controls = [r for r in group if r["background_control"] is not None]
        metrics = {}
        methods = ("prior", "old", "new") if compare else ("prior", "old")
        for method in methods:
            observations = [r[method] for r in eligible]
            if observations:
                metrics[method] = dict(iou=float(np.mean([v["iou"] for v in observations])),
                                       dice=float(np.mean([v["dice"] for v in observations])),
                                       neg_excluded=sum(v["negative_excluded"] for v in observations),
                                       all_positive_hits=sum(v["all_positives_inside"] for v in observations),
                                       mean_local_error_removed=float(np.mean([
                                           v["local_fp_removed"]/v["local_fp_total"] for v in observations])),
                                       lost_true_pixels=sum(v["lost_true_pixels"] for v in observations),
                                       kept_true_area_fraction=1-sum(v["lost_true_pixels"] for v in observations) /
                                       max(1, sum(v["previous_true_pixels"] for v in observations)))
        stat = dict(instances=len(group), eligible=len(eligible), initial_masks_without_false_positive=len(group)-len(eligible),
                    background_controls=len(controls), paired_metrics=metrics,
                    old_control_preserved=sum(r["control_old_preserved"] for r in controls))
        if compare:
            stat["new_control_preserved"] = sum(r["control_new_preserved"] for r in controls)
            stat["new_iou_better_than_old"] = sum(r["new"]["iou"] > r["old"]["iou"] for r in eligible)
            stat["new_iou_worse_than_old"] = sum(r["new"]["iou"] < r["old"]["iou"] for r in eligible)
            stat["new_iou_better_than_prior"] = sum(r["new"]["iou"] > r["prior"]["iou"] for r in eligible)
            stat["new_iou_worse_than_prior"] = sum(r["new"]["iou"] < r["prior"]["iou"] for r in eligible)
            stat["by_class"] = {}
            for label in sorted({r["label"] for r in eligible}):
                class_rows = [r for r in eligible if r["label"] == label]
                stat["by_class"][label] = dict(eligible=len(class_rows), mean_iou={
                    arm: float(np.mean([r[arm]["iou"] for r in class_rows])) for arm in methods})
        result[str(count)] = stat
    return result


@torch.inference_mode()
def run(cohort, baseline_only):
    files = [Path("sam2_segmenter.py"), Path("mural_point_postprocessing.py"), Path(__file__)]
    if not baseline_only:
        from mural_negative_refinement import refine_negative_mask
        files.append(Path("mural_negative_refinement.py"))
    code_hashes = {p.name: file_digest(p) for p in files}
    groups, hashes, manifest, total_tiles = cases(cohort)
    segmenter = load_segmenter(SAM_WEIGHTS)
    rows = []
    parity = False
    for path in sorted(groups):
        image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        shape = image.shape[:2]
        segmenter.predictor.set_image(image)
        for index, obj in groups[path]:
            for count in (1, 2):
                target, positive, labels = obj.tensors(count, False)
                target = target.astype(bool)
                prior = frozen_predict(segmenter, shape, positive, labels)
                neg = error_point(prior & ~target)
                control = background_control(prior, target, obj.negative)
                row = dict(image=path.as_posix(), target=index, label=obj.name, positive_count=count,
                           positives=positive, error_point=neg, background_control=control)
                for point, is_control in ((neg, False), (control, True)):
                    if point is None:
                        continue
                    points, signs = positive + [point], labels + [0]
                    old = frozen_predict(segmenter, shape, points, signs)
                    if not baseline_only:
                        new = refine_negative_mask(segmenter.predictor, points, signs, shape, previous_mask=prior)
                        if not parity:
                            actual = segmenter.segment_with_points(image, points, signs, refine_negatives=True,
                                                                   previous_mask=prior)
                            if not np.array_equal(new, actual):
                                raise ValueError("Cached evaluation and interactive entry point differ")
                            parity = True
                    if is_control:
                        row["control_old_preserved"] = bool(np.array_equal(old, prior))
                        if not baseline_only:
                            row["control_new_preserved"] = bool(np.array_equal(new, prior))
                    else:
                        row["prior"] = scores(prior, target, prior, positive, point)
                        row["old"] = scores(old, target, prior, positive, point)
                        if not baseline_only:
                            row["new"] = scores(new, target, prior, positive, point)
                rows.append(row)
    stat = summarize(rows, not baseline_only)
    if code_hashes != {p.name: file_digest(p) for p in files}:
        raise RuntimeError("Point inference or evaluation code changed during this run; repeat with frozen code")
    report = dict(protocol="The same frozen model, full tile and deterministic positive coordinates for both arms. "
                  "Add one negative at the deepest false positive of the common prior for this instance, "
                  "padding the tile with background to handle image edges. Score against the first human mask. "
                  "One and two positives rescore the same instances separately. Summaries are unweighted instance means "
                  "among masks with a false positive. A second independent control adds a negative on true "
                  "background already excluded by the prior. Regional removal is measured only on prior false "
                  "positives within 15 pixels. Reference-guided clicks simulate an operator; they are not actual user clicks.",
                  cohort=cohort, source_tiles=total_tiles, tiles_evaluated=len(groups), instances=sum(map(len, groups.values())),
                  selection="Six instances per observed class by stable SHA-256 rank" if cohort == "east" else
                            "All annotated instances on every positive tile of Building B fixed_03; no positive prompts on healthy tile",
                  manifest_sha256=file_digest(manifest), source_files=hashes,
                  checkpoint_sha256=file_digest(SAM_WEIGHTS), code_sha256=code_hashes,
                  gui_parity=parity, summary=stat, cases=rows)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{cohort}{'_baseline' if baseline_only else ''}.json"
    write_json(path, report)
    for name, metrics in stat.items():
        print(f"{name} positives: {metrics['eligible']} eligible, {metrics['paired_metrics']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("east", "building_b"))
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    run(args.cohort, args.baseline_only)
