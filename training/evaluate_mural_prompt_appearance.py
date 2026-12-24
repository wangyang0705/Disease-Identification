"""Evaluate the deployed instance prompts and appearance prompts on annotated mural tiles."""

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from mural_negative_refinement import refine_negative_mask
from training.evaluate_auto_workflow import SAM_WEIGHTS, read_cohort
from training.evaluate_mural import file_digest, load_segmenter
from training.evaluate_mural_negative_clicks import background_control, cases, error_point, frozen_predict
from training.finetune_mural import write_json
from training.prepare_external_repeat import PACKET


OUT = Path("train_logs/mural_prompt_appearance")
REMOTE_RADIUS = 64
ARMS = ("previous", "appearance")


def mean(values):
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def fraction(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def outside_disks(shape, points):
    mask = np.zeros(shape, dtype=np.uint8)
    for x, y in points:
        cv2.circle(mask, (int(x), int(y)), REMOTE_RADIUS, 1, -1)
    return mask == 0


def overlap(prediction, truth):
    n, m = int(prediction.sum()), int(truth.sum())
    hit = int(np.count_nonzero(prediction & truth))
    return dict(iou=hit / (n + m - hit), dice=2 * hit / (n + m),
                prediction_pixels=n, reference_pixels=m, intersection=hit)


def fixed_scores(mask, target, union, far_peers, points, labels):
    hits = [int(mask[y, x]) == label for (x, y), label in zip(points, labels)]
    remote_hits = int(np.count_nonzero(mask & far_peers))
    remote_total = int(far_peers.sum())
    return dict(instance=overlap(mask, target), same_class=overlap(mask, union),
                all_prompts_satisfied=all(hits), peer_pixels=remote_total,
                peer_pixels_selected=remote_hits, remote_peer_recall=fraction(remote_hits, remote_total))


def correction_scores(mask, prior, target, union, remote):
    wrong = prior & ~union & remote
    correct = prior & union & remote
    return dict(instance=overlap(mask, target), same_class=overlap(mask, union),
                remote_errors=int(wrong.sum()), remote_correct=int(correct.sum()),
                remote_errors_removed=int(np.count_nonzero(wrong & ~mask)),
                remote_correct_retained=int(np.count_nonzero(correct & mask)),
                new_pixels=int(np.count_nonzero(mask & ~prior)))


def paired_tile_interval(group, subject):
    by_image = defaultdict(list)
    for row in group:
        delta = row["appearance"][subject]["iou"] - row["previous"][subject]["iou"]
        by_image[row["image"]].append(delta)
    tiles = list(by_image.values())
    weights = np.asarray([len(values) for values in tiles])
    deltas = np.asarray([sum(values) for values in tiles])
    rng = np.random.default_rng(20261130)
    draws = rng.integers(0, len(tiles), (5000, len(tiles)))
    estimates = deltas[draws].sum(axis=1) / weights[draws].sum(axis=1)
    return dict(mean_difference=float(deltas.sum() / weights.sum()),
                paired_tile_bootstrap_95=np.quantile(estimates, [.025, .975]).tolist(),
                tiles=len(tiles), resamples=len(draws))


def summarize(rows, corrections):
    fixed, edited = {}, {}
    for clicks in (1, 3):
        group = [r for r in rows if r["clicks"] == clicks]
        stats = dict(instances=len(group), cases_with_distant_peers=sum(r[ARMS[0]]["peer_pixels"] > 0 for r in group),
                     negative_on_same_class=sum(r["negative_on_same_class"] for r in group))
        for arm in ARMS:
            values = [r[arm] for r in group]
            stats[arm] = {"all_clicks_satisfied": sum(r["all_prompts_satisfied"] for r in values),
                          "remote_peer_recall": mean(r["remote_peer_recall"] for r in values)}
            for subject in ("instance", "same_class"):
                by_label = {label: mean(r[arm][subject]["iou"] for r in group if r["label"] == label)
                            for label in sorted({r["label"] for r in group})}
                stats[arm][subject] = dict(mean_iou=mean(v[subject]["iou"] for v in values),
                                           mean_dice=mean(v[subject]["dice"] for v in values),
                                           class_macro_iou=mean(by_label.values()), per_class_iou=by_label)
        stats["paired_appearance_minus_previous_iou"] = {
            subject: paired_tile_interval(group, subject) for subject in ("instance", "same_class")}
        fixed[clicks] = stats
    for kind in ("inside_error", "already_outside"):
        group = [r for r in corrections if r["kind"] == kind]
        stats = dict(instances=len(group), cases_with_remote_errors=sum(r["previous"]["remote_errors"] > 0 for r in group))
        for arm in ("prior", *ARMS):
            values = [r[arm] for r in group]
            stats[arm] = dict(instance_iou=mean(v["instance"]["iou"] for v in values),
                              same_class_iou=mean(v["same_class"]["iou"] for v in values),
                              remote_error_removal=mean(fraction(v["remote_errors_removed"], v["remote_errors"]) for v in values),
                              remote_correct_retention=mean(fraction(v["remote_correct_retained"], v["remote_correct"]) for v in values),
                              changed_remote_error_cases=sum(v["remote_errors_removed"] > 0 for v in values),
                              mean_new_pixels=mean(v["new_pixels"] for v in values))
        edited[kind] = stats
    return dict(fixed=fixed, corrective=edited)


def check_binary(mask, shape):
    if not isinstance(mask, np.ndarray) or mask.shape != shape or mask.dtype != bool:
        raise RuntimeError("Expected a native-resolution boolean mask from the segmentation method")
    return mask


@torch.inference_mode()
def run(cohort):
    from mural_prompt_appearance import match_embedded_content

    sources = [Path(name) for name in ("mural_prompt_appearance.py", "sam2_segmenter.py",
               "mural_negative_refinement.py", "mural_point_postprocessing.py",
               "training/evaluate_mural_negative_clicks.py", "training/finetune_mural.py",
               "training/evaluate_auto_workflow.py", "training/evaluate_west_pilot.py")]
    sources.append(Path(__file__))
    hashes = {p.name: file_digest(p) for p in sources}
    groups, evidence, manifest, total_tiles = cases(cohort)
    tiles, _, _ = read_cohort("east_val" if cohort == "east" else "batch", PACKET)
    model = load_segmenter(SAM_WEIGHTS)
    parity = set()
    rows, corrections = [], []
    for tile_number, path in enumerate(sorted(groups), 1):
        image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        shape = image.shape[:2]
        unions = defaultdict(lambda: np.zeros(shape, dtype=bool))
        for _, obj in tiles[path]:
            h, w = obj.mask.shape
            unions[obj.name][obj.y:obj.y+h, obj.x:obj.x+w] |= obj.mask.astype(bool)
        model.predictor.set_image(image)

        def predict(arm, points, signs, prior=None):
            if arm == "appearance":
                # The GUI tracks whether a new positive was added since the preview.
                # The common-prior experiment adds only a negative in both arms.
                expand = prior is None
                mask = match_embedded_content(model.predictor, image, points, signs,
                                              previous_mask=prior, expand_from_positive=expand)
                options = dict(match_appearance=True, previous_mask=prior, expand_from_positive=expand)
            elif 0 in signs:
                mask = refine_negative_mask(model.predictor, points, signs, shape, previous_mask=prior)
                options = dict(refine_negatives=True, previous_mask=prior)
            else:
                mask = frozen_predict(model, shape, points, signs)
                options = dict(refine_negatives=True)
            check_binary(mask, shape)
            key = (arm, "correction" if prior is not None else f"{len(points)}_clicks")
            if key not in parity:
                public = model.segment_with_points(image, points, signs, **options)
                if not np.array_equal(mask, check_binary(public, shape)):
                    raise RuntimeError(f"Cached and public image segmentation disagree on {key}")
                parity.add(key)
            return mask

        for index, obj in groups[path]:
            union = unions[obj.name]
            prior = None
            for clicks in (1, 3):
                target, points, signs = obj.tensors(clicks, False)
                target = target.astype(bool)
                positives = [p for p, sign in zip(points, signs) if sign == 1]
                peers = union & ~target & outside_disks(shape, positives)
                row = dict(image=path.as_posix(), target=index, label=obj.name, clicks=clicks,
                           points=points, signs=signs, negative_on_same_class=any(
                               union[y, x].item() for (x, y), sign in zip(points, signs) if sign == 0))
                for arm in ARMS:
                    mask = predict(arm, points, signs)
                    if arm == "previous" and clicks == 1:
                        prior = mask
                    row[arm] = fixed_scores(mask, target, union, peers, points, signs)
                rows.append(row)
            positive = [obj.positives[0]]
            error = error_point(prior & ~union)
            control = background_control(prior, union, obj.negative)
            for kind, negative in (("inside_error", error), ("already_outside", control)):
                if negative is None:
                    continue
                remote = outside_disks(shape, [negative])
                points, signs = positive + [negative], [1, 0]
                row = dict(image=path.as_posix(), target=index, label=obj.name, kind=kind,
                           points=points, signs=signs, prior=correction_scores(prior, prior, target, union, remote))
                for arm in ARMS:
                    mask = predict(arm, points, signs, prior)
                    row[arm] = correction_scores(mask, prior, target, union, remote)
                    row[arm]["positive_kept"] = bool(mask[positive[0][1], positive[0][0]])
                    row[arm]["negative_excluded"] = not bool(mask[negative[1], negative[0]])
                corrections.append(row)
        print(f"{cohort}: tile {tile_number}/{len(groups)} ({path.name})", flush=True)
    if hashes != {p.name: file_digest(p) for p in sources}:
        raise RuntimeError("Inference or evaluation code changed during this run; rerun after freezing")
    report = dict(cohort=cohort, total_tiles=total_tiles, prompted_tiles=len(groups), instances=len(rows)//2,
                  source_files=evidence, manifest_sha256=file_digest(manifest), code_sha256=hashes,
                  checkpoint=SAM_WEIGHTS.as_posix(), checkpoint_sha256=file_digest(SAM_WEIGHTS),
                  public_api_parity=sorted([list(p) for p in parity]),
                  protocol=dict(fixed="Same deterministic reference clicks for each target and both methods, "
                               "all at once, no prior. One interior positive or two positives and the predefined nearby negative.",
                               scoring="Equal weight per prompted instance. Grouped score compares the prediction "
                               "against the union of every annotation with the clicked class on that tile. "
                               "Other same-class annotations may differ visually; background has no appearance labels.",
                               remote_peer="Recall on the full same-class union outside the prompted instance and "
                               "more than 64 native pixels from every positive. Average only cases with eligible pixels.",
                               corrective="Common previous deployed 1-positive contour, identical prior and clicks. "
                               "Negative at deepest false positive outside same-class union, and separately at a "
                               "true background point already outside. Remote removal and retention measured "
                               "outside a 64-native-pixel disk around the negative; mean of eligible case ratios.",
                               reference="First-reader annotations; simulated clicks. Both fixed budgets rescore the same instances."),
                  summary=summarize(rows, corrections), cases=rows, corrections=corrections)
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / f"{cohort}.json", report)
    print(report["summary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("east", "building_b"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run(args.cohort)
