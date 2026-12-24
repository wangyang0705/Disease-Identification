"""Isolate post-decoder prompt propagation with a shared initial SAM mask."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

import mural_prompt_appearance as appearance
from training.evaluate_auto_workflow import SAM_WEIGHTS, read_cohort
from training.evaluate_mural import file_digest, load_segmenter
from training.evaluate_mural_negative_clicks import error_point, frozen_predict
from training.evaluate_mural_prompt_appearance import correction_scores, fixed_scores, fraction, mean, outside_disks
from training.evaluate_mural_repeated_content import selected_crops
from training.finetune_mural import write_json
from training.prepare_external_repeat import PACKET
from training.summarize_mural_classic_clicks import tile_weights


OUT = Path("train_logs/mural_prompt_propagation_ablation")
ARCHIVE = Path("train_logs/mural_prompt_appearance")
ARMS = ("off", "positive", "both")
PROTOCOL = {
    "arm_definition": "Keep all user clicks in the same SAM decoder, same prior, component selection and final hard click constraints. "
                      "Compute the initial mask once per trial. Off uses it directly. Positive supplies just positive appearance "
                      "and template examples to the frozen propagation layer. Both supplies all examples including negative "
                      "competition/veto, negative texture templates and deletion. Positive vs both measures their joint contribution.",
    "fixed": "Building B fixed_03, all targets under first-reader reference. From an empty mask supply 1 positive or 2 positive + "
             "1 negative, same points as existing external replay. All three arms share each starting mask. Remote peers are pixels of "
             "other instances classed identically outside a 64px radius from all positive clicks. Different instances may differ in appearance.",
    "correction": "Same archived legacy 1-positive prior in all arms, then add a negative at the deepest false-positive region outside "
                  "the class union. All arms share SAM's local correction. Do not expand from positives on negative-only corrections. "
                  "Measure removal of prior wrong pixels and retention of prior class-correct pixels >64px from negative, "
                  "mean across eligible cases with nonempty denominator.",
    "control": "Previously selected two A-east development crops per disease (10 total), right copy exactly duplicates the left or "
               "is brightened by +8 RGB. Click only left. Measure positive remote lesion recall and negative remote ring removal and "
               "true-foreground retention against the identical synthetic 10px outward-error prior. Score right copy only.",
    "inference": "Deployed weights and frozen propagation hyperparameters, no fitting; native scale. Positive patterns may request "
                 "a destination proposal from the same frozen SAM for verifying a transferred outline. Fixed global start/decoder "
                 "is identical in each ablation. Nil masks and all explicit user clicks remain in the scoring.",
    "analysis": "Equal weight per prompted instance for mean IoU; 5000 paired tile bootstrap replicates stratified by the two "
                "walls, including the one healthy tile (no prompts). B comparisons retrospective on 16 previously evaluated tiles. "
                "Protocol and arms fixed before obtaining the ablation outcomes. Unadjusted percentile intervals conditional on these walls."
}


def digest_mask(mask):
    return hashlib.sha256(np.ascontiguousarray(mask, dtype=bool).tobytes()).hexdigest()


class SharedImage:
    """Reuse the identical image encoding and frozen production functions across all cases on one tile."""

    def __init__(self, model, image):
        self.model, self.image = model, image
        model.predictor.set_image(image)
        self.material = appearance._material_features(image)
        self.semantic = appearance._semantic_features(model.predictor)

    def arm_masks(self, points, labels, prior=None, *, verify_public=False):
        expand = prior is None
        points, labels, prior, expand = appearance._validate(self.image, points, labels, prior, expand)
        predictor = self.model.predictor
        proposed = appearance._decode(predictor, points, labels, prior)
        base = appearance._starting_mask(predictor, points, labels, prior, proposed, expand)
        before = digest_mask(base)
        refs = appearance._exemplars(self.material, self.semantic, points, labels)
        patterns = appearance._patterns(predictor, self.image, points, labels, prior, proposed, (0, 0))
        masks = {"off": base.copy()}
        x, y = np.rint(points).astype(int).T
        masks["off"][y, x] = labels
        for arm in ("positive", "both"):
            if arm == "positive" and not expand:
                masks[arm] = masks["off"].copy()
                continue
            if arm == "both" and not (labels == 0).any():
                masks[arm] = masks["positive"].copy()
                continue
            examples = [r for r in refs if r[0] or arm == "both"]
            templates = [p for p in patterns if p[0] or arm == "both"]
            mask = appearance._combine(predictor, self.image, self.material, self.semantic, examples, templates,
                                       base, proposed, expand, (0, 0))
            mask[y, x] = labels
            masks[arm] = mask
        if before != digest_mask(base) or not all(np.array_equal(mask[y, x], labels) for mask in masks.values()):
            raise RuntimeError("Shared base was mutated or click constraints differ")
        if verify_public:
            full = self.model.segment_with_points(self.image, points, labels, previous_mask=prior,
                       match_appearance=True, expand_from_positive=expand)
            if not np.array_equal(masks["both"], full):
                raise RuntimeError("Full arm differs from deployed application entry")
        return masks, before


def pair_intervals(rows, manifest):
    names, weights = tile_weights(manifest)
    differences = []
    for group, metrics in rows:
        counts = np.zeros(len(names), dtype=int)
        sums = {arm: np.zeros(len(names)) for arm in ARMS}
        for row in group:
            j = names.index(Path(row["image"]).name)
            counts[j] += 1
            for arm in ARMS:
                sums[arm][j] += row[arm]["instance"]["iou"]
        drawn = weights @ counts
        for candidate, previous in (("positive", "off"), ("both", "positive"), ("both", "off")):
            delta = sums[candidate] - sums[previous]
            draws = (weights @ delta)[drawn > 0] / drawn[drawn > 0]
            differences.append(dict(condition=metrics, candidate=candidate, baseline=previous,
                 delta_iou_pp=100*float(delta.sum()/counts.sum()),
                 ci95_pp=(100*np.percentile(draws, [2.5, 97.5])).tolist(), defined_draws=len(draws)))
    return differences


def summarize_b(rows, corrected, manifest):
    fixed, edits = {}, {}
    interval_groups = []
    for clicks in (1, 3):
        group = [r for r in rows if r["clicks"] == clicks]
        interval_groups.append((group, f"fixed_{clicks}"))
        fixed[clicks] = table = {}
        for arm in ARMS:
            scores = [r[arm] for r in group]
            table[arm] = dict(n=len(scores), mean_iou=mean(r["instance"]["iou"] for r in scores),
                       mean_dice=mean(r["instance"]["dice"] for r in scores),
                       same_class_iou=mean(r["same_class"]["iou"] for r in scores),
                       eligible_remote=sum(r["peer_pixels"] > 0 for r in scores),
                       remote_peer_recall=mean(r["remote_peer_recall"] for r in scores),
                       extra_foreground_pixels=sum(r["extra_foreground"] for r in scores),
                       removed_foreground_pixels=sum(r["removed_foreground"] for r in scores),
                       changed_cases=sum(r["extra_foreground"] + r["removed_foreground"] > 0 for r in scores),
                       by_class={c: mean(r[arm]["instance"]["iou"] for r in group if r["label"] == c)
                                 for c in sorted({r["label"] for r in group})})
    interval_groups.append((corrected, "iterative_negative"))
    for arm in ARMS:
        scores = [r[arm] for r in corrected]
        edits[arm] = dict(n=len(scores), mean_iou=mean(r["instance"]["iou"] for r in scores),
                    eligible_wrong=sum(r["remote_errors"] > 0 for r in scores),
                    eligible_correct=sum(r["remote_correct"] > 0 for r in scores),
                    mean_remote_removed=mean(fraction(r["remote_errors_removed"], r["remote_errors"]) for r in scores),
                    mean_remote_retained=mean(fraction(r["remote_correct_retained"], r["remote_correct"]) for r in scores),
                    total_remote_wrong_removed=sum(r["remote_errors_removed"] for r in scores),
                    total_remote_correct_lost=sum(r["remote_correct"] - r["remote_correct_retained"] for r in scores))
    return dict(fixed=fixed, corrections=edits, intervals=pair_intervals(interval_groups, manifest))


def natural(model):
    tiles, hashes, manifest = read_cohort("batch", PACKET)
    archive = json.loads((ARCHIVE / "building_b.json").read_bytes())
    historical = {(r["image"], r["target"], r["clicks"]): r for r in archive["cases"]}
    old_edits = {(r["image"], r["target"]): r for r in archive["corrections"] if r["kind"] == "inside_error"}
    if archive["manifest_sha256"] != file_digest(manifest) or archive["checkpoint_sha256"] != file_digest(SAM_WEIGHTS):
        raise ValueError("External cohort or deployed model mismatch")
    rows, corrections, public_checks = [], [], set()
    for path, entries in sorted(tiles.items()):
        if not entries:
            continue
        image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        shared = SharedImage(model, image)
        shape = image.shape[:2]
        unions = defaultdict(lambda: np.zeros(shape, dtype=bool))
        for _, obj in entries:
            h, w = obj.mask.shape
            unions[obj.name][obj.y:obj.y+h, obj.x:obj.x+w] |= obj.mask.astype(bool)
        for index, (_, obj) in enumerate(entries, 1):
            union = unions[obj.name]
            for clicks in (1, 3):
                target, points, signs = obj.tensors(clicks, False)
                target = target.astype(bool)
                peer_mask = union & ~target & outside_disks(shape, [p for p, v in zip(points, signs) if v])
                key = (path.as_posix(), index, clicks)
                replay = historical[key]
                if replay["points"] != [list(p) for p in points] or replay["signs"] != list(signs):
                    raise ValueError(f"Archived prompt mismatch {key}")
                masks, start_digest = shared.arm_masks(points, signs, verify_public=clicks not in public_checks)
                public_checks.add(clicks)
                row = dict(image=key[0], target=index, label=obj.name, clicks=clicks, points=points, signs=signs,
                           starting_mask_sha256=start_digest)
                for arm, mask in masks.items():
                    score = fixed_scores(mask, target, union, peer_mask, points, signs)
                    score["extra_foreground"] = int(np.count_nonzero(mask & ~masks["off"]))
                    score["removed_foreground"] = int(np.count_nonzero(masks["off"] & ~mask))
                    row[arm] = score
                if row["both"]["instance"] != replay["appearance"]["instance"]:
                    raise ValueError(f"Archived native resolution overlap mismatch {key}")
                rows.append(row)
            first = [obj.positives[0]]
            prior = frozen_predict(model, shape, first, [1])
            negative = error_point(prior & ~union)
            if negative is None:
                continue
            points, labels = first + [negative], [1, 0]
            masks, shared_sha = shared.arm_masks(points, labels, prior, verify_public="edit" not in public_checks)
            public_checks.add("edit")
            row = dict(image=path.as_posix(), target=index, label=obj.name, points=points, signs=labels,
                       prior_sha256=digest_mask(prior), starting_mask_sha256=shared_sha)
            for arm, mask in masks.items():
                row[arm] = correction_scores(mask, prior, target, union, outside_disks(shape, [negative]))
            if row["both"]["instance"] != old_edits[path.as_posix(), index]["appearance"]["instance"]:
                raise ValueError("Archived correction differs")
            corrections.append(row)
        print(f"{path.name}: {len(rows)//2} external targets", flush=True)
    if len(rows) != len(historical) or len(corrections) != len(old_edits):
        raise ValueError("Incomplete external replay")
    return dict(fixed=rows, corrections=corrections, summary=summarize_b(rows, corrections, manifest),
                inputs=hashes, manifest_sha256=file_digest(manifest),
                public_api_pixel_parity=sorted(map(str, public_checks)),
                archived_full_arm_aggregates_identical=dict(fixed=len(rows), iterative=len(corrections)))


def repeated(model):
    rows = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    for meta, image, target, point in selected_crops():
        side = image.shape[1]
        grown = cv2.dilate(target.view(np.uint8), kernel).astype(bool)
        ring = grown & ~target
        negative = error_point(ring)
        prior = np.tile(grown, (1, 2))
        for shift in (0, 8):
            twin = np.clip(image.astype(np.int16) + shift, 0, 255).astype(np.uint8)
            canvas = np.concatenate([image, twin], axis=1)
            shared = SharedImage(model, canvas)
            fg, fg_sha = shared.arm_masks([point], [1], verify_public=not rows)
            edits, edit_sha = shared.arm_masks([point, negative], [1, 0], prior, verify_public=not rows)
            row = dict(**meta, shift=shift, point=point, negative=negative, correction_prior_sha256=digest_mask(prior),
                       positive_start_sha256=fg_sha, correction_start_sha256=edit_sha)
            for arm in ARMS:
                selected, kept = fg[arm][:, side:], edits[arm][:, side:]
                row[arm] = dict(remote_lesion_recall=fraction(np.count_nonzero(selected & target), target.sum()),
                           remote_ring_removed=fraction(np.count_nonzero(ring & ~kept), ring.sum()),
                           remote_true_retained=fraction(np.count_nonzero(target & kept), target.sum()))
            rows.append(row)
    aggregates = {shift: {arm: {key: mean(r[arm][key] for r in rows if r["shift"] == shift) for key in rows[0][arm]}
                          for arm in ARMS} for shift in (0, 8)}
    return dict(fixed_crops_and_brightness_variants=rows, summary=aggregates)


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    code = [Path(appearance.__file__), Path("mural_negative_refinement.py"), Path("mural_point_postprocessing.py"),
            Path("sam2_segmenter.py"), Path(__file__), Path("training/evaluate_mural_prompt_appearance.py"),
            Path("training/evaluate_mural_repeated_content.py"), Path("training/evaluate_mural_negative_clicks.py"),
            Path("training/evaluate_auto_workflow.py"), Path("training/finetune_mural.py"),
            Path("training/summarize_mural_classic_clicks.py")]
    evidence = {path.name: file_digest(path) for path in code}
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "protocol.json", PROTOCOL)
    weights = file_digest(SAM_WEIGHTS)
    model = load_segmenter(SAM_WEIGHTS)
    for name, run in (("building_b", natural), ("controlled", repeated)):
        report = run(model)
        if evidence != {p.name: file_digest(p) for p in code} or weights != file_digest(SAM_WEIGHTS):
            raise ValueError("Inference inputs changed during the run")
        write_json(OUT / f"{name}.json", dict(protocol_sha256=file_digest(OUT / "protocol.json"),
                   code_sha256=evidence, weights=SAM_WEIGHTS.as_posix(), weights_sha256=weights, **report))
        print(f"Completed {name}", flush=True)


if __name__ == "__main__":
    main()
