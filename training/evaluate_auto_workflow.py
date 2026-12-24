"""Evaluate zero-click binary damage segmentation and selective, simulated SAM corrections."""

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from training.evaluate_mural import file_digest, load_segmenter
from training.evaluate_west_pilot import ARCHIVED_CONTROLS, CLASSES, PILOT, load_tiles
from training.finetune_mural import dataset, write_json


SOURCES = Path("train_logs/mural_decoder_v1/sources.json")
SAM_WEIGHTS = Path("mural_dataset/trained_sam2_model_best.pth")
REPORT_THRESHOLDS = (.3, .5, .7)
ACCEPT = .7
REPLACE = .3
STAGES = ("auto", "corrected")


def ratio(a, b):
    return a / b if b else None


@dataclass
class Region:
    x: int
    y: int
    mask: np.ndarray
    area: int

    @classmethod
    def from_full_mask(cls, mask):
        x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
        if not w:
            return None
        cropped = mask[y:y+h, x:x+w].astype(bool)
        return cls(x, y, cropped, int(np.count_nonzero(cropped)))

    def paste(self, canvas):
        h, w = self.mask.shape
        canvas[self.y:self.y+h, self.x:self.x+w] |= self.mask


def components(binary):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    regions = []
    for i in range(1, count):
        x, y, w, h, area = map(int, stats[i])
        regions.append(Region(x, y, labels[y:y+h, x:x+w] == i, area))
    return regions


def iou_matrix(targets, preds):
    scores = np.zeros((len(targets), len(preds)), dtype=np.float64)
    if not preds:
        return scores
    boxes = np.array([(p.x, p.y, p.x+p.mask.shape[1], p.y+p.mask.shape[0]) for p in preds])
    for i, t in enumerate(targets):
        th, tw = t.mask.shape
        left, top = np.maximum(boxes[:, :2], (t.x, t.y)).T
        right, bottom = np.minimum(boxes[:, 2:], (t.x+tw, t.y+th)).T
        for j in np.flatnonzero((left < right) & (top < bottom)):
            p = preds[j]
            x0, y0, x1, y1 = left[j], top[j], right[j], bottom[j]
            a = t.mask[y0-t.y:y1-t.y, x0-t.x:x1-t.x]
            b = p.mask[y0-p.y:y1-p.y, x0-p.x:x1-p.x]
            intersection = np.count_nonzero(a & b)
            scores[i, j] = intersection / (t.area+p.area-intersection)
    return scores


def match(scores, threshold, locked=None):
    """Maximize number of eligible one-to-one pairs, then their summed IoU."""
    pairs = dict(locked or {})
    rows = np.array(sorted(set(range(scores.shape[0])) - pairs.keys()), dtype=int)
    cols = np.array(sorted(set(range(scores.shape[1])) - set(pairs.values())), dtype=int)
    if not (rows.size and cols.size):
        return pairs
    sub = scores[np.ix_(rows, cols)]
    eligible = sub >= threshold
    bonus = min(sub.shape) + 1
    costs = np.where(eligible, -(bonus + sub), 0.)
    r_idx, c_idx = linear_sum_assignment(costs)
    for r, c in zip(r_idx, c_idx):
        if eligible[r, c]:
            pairs[int(rows[r])] = int(cols[c])
    return pairs


def read_cohort(name, batch):
    if name.startswith("east_"):
        split = name.removeprefix("east_")
        splits, manifest = dataset(SOURCES)
        expected = {row["image"]: row["sha256"] for row in json.loads(SOURCES.read_bytes())}
        tiles, files = {}, {}
        for row in manifest:
            if row["split"] == split:
                path = Path(row["image"])
                pixels = cv2.imread(str(path))
                decoded_digest = hashlib.sha256(pixels).hexdigest()
                if decoded_digest != expected[row["image"]]:
                    raise ValueError(f"East image checksum differs: {path}")
                tiles[path] = []
                files[path.as_posix()] = dict(png=file_digest(path), bgr_sha256=decoded_digest,
                                              json=file_digest(Path(row["annotation"])), xy=row["xy"])
        for sample in splits[split]:
            group = tiles[Path(sample.tile)]
            group.append((None, sample))
        return tiles, files, SOURCES
    path = {"west_pilot": PILOT, "west_controls": ARCHIVED_CONTROLS, "batch": batch}[name]
    if path is None:
        raise ValueError("--batch DIRECTORY is required with --cohort batch")
    tiles, files = load_tiles(path, archived_controls=name == "west_controls")
    return tiles, files, path / "tiles.csv"


class Corrector:
    def __init__(self):
        self.model = None
        self.checked = False

    def set_image(self, image):
        if self.model is None:
            self.model = load_segmenter(SAM_WEIGHTS)
        self.image = image
        self.model.predictor.set_image(image)

    def predict(self, coords, labels):
        masks, _, _ = self.model.predictor.predict(np.array(coords), np.array(labels), multimask_output=False)
        mask = self.model.postprocess_point_mask(masks[0], self.image.shape[:2], coords, labels)
        if not self.checked:
            normal = self.model.segment_with_points(self.image, coords, labels)
            if not np.array_equal(normal, mask):
                raise RuntimeError("Cached point evaluation differs from the GUI entry point")
            self.checked = True
        return mask


def union_metrics(targets_mask, preds):
    pred = np.zeros_like(targets_mask)
    for p in preds:
        p.paste(pred)
    inter = int(np.count_nonzero(pred & targets_mask))
    a, b = int(np.count_nonzero(targets_mask)), int(np.count_nonzero(pred))
    return dict(gt_pixels=a, pred_pixels=b, intersection=inter, union=a+b-inter,
                union_iou=ratio(inter, a+b-inter), dice=ratio(2*inter, a+b),
                area_error_px=b-a, absolute_area_error_px=abs(b-a))


def stage_metrics(targets_union, preds, assignments):
    result = union_metrics(targets_union, preds)
    result["predictions"] = len(preds)
    for t, pairs in assignments.items():
        result[f"tp{int(100*t)}"] = len(pairs)
    return result


def evaluate_tile(path, entries, auto, corrector):
    image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    binary = auto.predict(image)
    if binary.shape != image.shape[:2] or binary.dtype != bool:
        raise ValueError(f"Expected native binary automatic mask at {path}")
    preds = components(binary)
    targets = [Region(s.x, s.y, s.mask.astype(bool), int(np.count_nonzero(s.mask))) for _, s in entries]
    target_union = np.zeros(image.shape[:2], dtype=bool)
    for g in targets:
        g.paste(target_union)
    auto_scores = iou_matrix(targets, preds)
    auto_pairs = {t: match(auto_scores, t) for t in REPORT_THRESHOLDS}
    accepted = auto_pairs[ACCEPT]
    records = []
    for i, (shape_ids, s) in enumerate(entries):
        record = dict(target=i+1, annotation_shape_indices=shape_ids, label=s.name,
                      gt_pixels=targets[i].area, best_auto_iou=float(auto_scores[i].max(initial=0)),
                      auto_accepted=i in accepted)
        append_pairs(record, "auto", i, auto_pairs, auto_scores)
        records.append(record)
    result = dict(image=path.as_posix(), pixels=int(binary.size), instances=len(targets),
                  auto=stage_metrics(target_union, preds, auto_pairs))
    if corrector is None:
        return result, records
    linked = match(auto_scores, REPLACE, accepted)
    final = preds.copy()
    attempted = [i for i in range(len(targets)) if i not in accepted]
    if attempted:
        corrector.set_image(image)
    for i in attempted:
        _, sample = entries[i]
        _, coords, labels = sample.tensors(3, False)
        mask = corrector.predict(coords, labels)
        correction = Region.from_full_mask(mask)
        old = linked.get(i)
        action = "empty"
        if correction is not None:
            if old is None:
                action = "add"
                final.append(correction)
            else:
                action = "replace"
                final[old] = correction
        records[i].update(action=action, original_component=None if old is None else old+1,
                          points=coords, point_labels=labels,
                          prompted_iou=0. if correction is None else float(iou_matrix([targets[i]], [correction])[0, 0]))
    final_scores = iou_matrix(targets, final)
    # At the acceptance threshold an original accepted target retains its unchanged region.
    # Other reporting thresholds use unrestricted optimum matching, as in the automatic stage.
    final_pairs = {t: match(final_scores, t, accepted if t == ACCEPT else None) for t in REPORT_THRESHOLDS}
    for i, record in enumerate(records):
        append_pairs(record, "corrected", i, final_pairs, final_scores)
    result["corrected"] = stage_metrics(target_union, final, final_pairs)
    result["corrections"] = dict(accepted=len(accepted), attempts=len(attempted),
                                 clicks=sum(len(records[i]["points"]) for i in attempted),
                                 rescued=len(final_pairs[ACCEPT])-len(accepted),
                                 empty=sum(records[i]["action"] == "empty" for i in attempted),
                                 replaced=sum(records[i]["action"] == "replace" for i in attempted),
                                 added=sum(records[i]["action"] == "add" for i in attempted))
    return result, records


def append_pairs(record, stage, i, all_pairs, scores):
    for t, pairs in all_pairs.items():
        j = pairs.get(i)
        key = f"{stage}_{int(100*t)}"
        record[key] = None if j is None else dict(component=j+1, iou=float(scores[i, j]))


def summarize(tiles, instances, stage):
    n = len(tiles)
    gt = sum(tile["instances"] for tile in tiles)
    stats = [tile[stage] for tile in tiles]
    totals = {k: sum(s[k] for s in stats) for k in
              ("gt_pixels", "pred_pixels", "intersection", "union", "absolute_area_error_px", "predictions")}
    area_error = totals["pred_pixels"]-totals["gt_pixels"]
    result = dict(tiles=n, instances=gt, predicted_instances=totals["predictions"],
                  micro_pixel_iou=ratio(totals["intersection"], totals["union"]),
                  micro_pixel_dice=ratio(2*totals["intersection"], totals["gt_pixels"]+totals["pred_pixels"]),
                  tile_mean_iou=ratio(sum(s["union_iou"] or 0 for s in stats),
                                      sum(s["union_iou"] is not None for s in stats)),
                  signed_area_error_pixels=area_error, mean_absolute_area_error_pixels=totals["absolute_area_error_px"]/n,
                  pred_fraction=totals["pred_pixels"]/sum(t["pixels"] for t in tiles),
                  nonempty_tiles=sum(s["pred_pixels"] > 0 for s in stats))
    rows = []
    rng = np.random.default_rng(42)
    indices = rng.integers(0, n, (2000, n))
    counts = np.array([t["instances"] for t in tiles])
    for t in REPORT_THRESHOLDS:
        suffix = int(100*t)
        tp_by_tile = np.array([s[f"tp{suffix}"] for s in stats])
        tp = int(tp_by_tile.sum())
        fp, fn = totals["predictions"]-tp, gt-tp
        boot_gt = counts[indices].sum(axis=1)
        valid = boot_gt > 0
        ci = None
        if valid.any():
            samples = tp_by_tile[indices[valid]].sum(axis=1)/boot_gt[valid]
            ci = np.quantile(samples, (.025, .975)).tolist()
        rows.append(dict(iou=t, true_positive=tp, false_positive=fp, false_negative=fn,
                         recall=ratio(tp, gt), precision=ratio(tp, tp+fp), f1=ratio(2*tp, 2*tp+fp+fn),
                         fp_per_tile=fp/n, recall_tile_bootstrap_ci95=ci))
    result["thresholds"] = rows
    result["per_class"] = {}
    for label in sorted(CLASSES):
        subset = [r for r in instances if r["label"] == label]
        result["per_class"][label] = {
            "instances": len(subset),
            **{f"recall{int(100*t)}": ratio(sum(r[f"{stage}_{int(100*t)}"] is not None for r in subset), len(subset))
               for t in REPORT_THRESHOLDS}}
    return result


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_cohort(directory, tiles, records, meta):
    directory.mkdir(parents=True, exist_ok=True)
    stages = [s for s in STAGES if s in tiles[0]]
    summary = {stage: summarize(tiles, records, stage) for stage in stages}
    if "corrected" in stages:
        summary["corrections"] = {k: sum(t["corrections"][k] for t in tiles) for k in tiles[0]["corrections"]}
    write_json(directory/"summary.json", dict(**meta, results=summary))
    write_json(directory/"tiles.json", tiles)
    write_json(directory/"instances.json", records)
    write_csv(directory/"thresholds.csv", [dict(stage=stage, **row) for stage in stages for row in summary[stage]["thresholds"]])
    write_csv(directory/"by_class.csv", [dict(stage=stage, label=label, **v) for stage in stages
                                         for label, v in summary[stage]["per_class"].items()])
    write_csv(directory/"per_tile.csv", [dict(image=t["image"], instances=t["instances"], stage=stage, **t[stage])
                                         for t in tiles for stage in stages])
    print(directory, {s: (summary[s]["micro_pixel_iou"], tiles[0].get("corrections") is not None,
                          summary[s]["thresholds"][-1]["recall"]) for s in stages}, flush=True)


PROTOCOL = {
    "automatic": "Native RGB tile only. Split the returned binary mask into all 8-connected components.",
    "instance_matching": "Binary, class-agnostic one-to-one matching per tile at each inclusive IoU cutoff. "
                         "Maximize count then summed IoU. Class recall uses the matched reference labels.",
    "acceptance": "Auto component/reference match at IoU >=0.70, a reference-based research proxy.",
    "correction": "Lock accepted pairs. Match remaining references to remaining components at IoU >=0.30. "
                  "For every remaining reference supply the existing deterministic SAM three-click protocol "
                  "(two interior positives and one nearby exterior negative if available). "
                  "Replace its assigned component or add an instance if unassigned. Empty proposals leave the draft "
                  "unchanged. Keep surplus components. At 0.70 lock accepted pairs when scoring edited instances.",
    "scope": "Oracle target selection and simulated points. No measurement of human time or actual acceptance. "
             "SAM receives native RGB and points, with no original mask prompt. Overlapping masks counted once "
             "for pixel metrics. A both-empty tile has undefined IoU and Dice; report its negative prediction status.",
    "intervals": "Percentile tile bootstrap for instance recall, 2000 resamples, seed 42. "
                 "Conditional on sampled tiles; overlapping tiles from one wall may still be correlated.",
}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--auto-variant", choices=("unet", "sam-proposals"), default="unet")
    parser.add_argument("--cohort", choices=("east_val", "east_test", "west_pilot", "west_controls", "batch"),
                        nargs="+", default=("east_test", "west_pilot", "west_controls"))
    parser.add_argument("--batch", type=Path)
    parser.add_argument("--auto-only", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("train_logs/mural_auto_v1/evaluation"))
    args = parser.parse_args()
    cv2.setNumThreads(2)
    from mural_auto_segmenter import DEFAULT_CHECKPOINT, MuralAutoSegmenter
    if args.auto_variant == "unet":
        auto = MuralAutoSegmenter()
    else:
        from mural_auto_proposals import SAMProposalSegmenter
        auto = SAMProposalSegmenter()
    corrector = None if args.auto_only else Corrector()
    provenance = {str(p): file_digest(p) for p in
                  [Path(DEFAULT_CHECKPOINT), Path("mural_auto_segmenter.py"), Path(__file__)]}
    if corrector is not None or args.auto_variant == "sam-proposals":
        sam_sha = file_digest(SAM_WEIGHTS)
        frozen = json.loads(Path("train_logs/mural_decoder_v1/comparison.json").read_bytes())["deployment"]["sha256"]
        if sam_sha != frozen:
            raise ValueError("Interactive SAM checkpoint differs from frozen east-wall selection")
        provenance[str(SAM_WEIGHTS)] = sam_sha
        for script in ("sam2_segmenter.py", "mural_point_postprocessing.py", "checkpoints/sam2.1_hiera_l.pt"):
            provenance[script] = file_digest(Path(script))
    if args.auto_variant == "sam-proposals":
        provenance["mural_auto_proposals.py"] = file_digest(Path("mural_auto_proposals.py"))
    for name in args.cohort:
        tiles, files, manifest = read_cohort(name, args.batch)
        tile_rows, records = [], []
        for index, (path, entries) in enumerate(tiles.items(), 1):
            tile, rows = evaluate_tile(path, entries, auto, corrector)
            tile_rows.append(tile)
            records.extend(dict(image=path.as_posix(), **r) for r in rows)
            if index % 10 == 0:
                print(f"{name} {index}/{len(tiles)} tiles", flush=True)
        cohort = args.batch.name if name == "batch" else name
        directory = args.out / args.auto_variant / ("auto_only" if args.auto_only else "workflow") / cohort
        save_cohort(directory, tile_rows, records,
                    dict(cohort=cohort, variant=args.auto_variant, auto_only=args.auto_only, protocol=PROTOCOL,
                         sha256=provenance, manifest=str(manifest), manifest_sha256=file_digest(manifest),
                         images=files, torch_version=torch.__version__, numpy_version=np.__version__))


if __name__ == "__main__":
    main()
