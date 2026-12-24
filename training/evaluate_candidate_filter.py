"""Fit an east-wall candidate filter and evaluate the frozen selection across walls."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import joblib
import numpy as np
import sklearn
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from mural_auto_proposals import SAMProposalSegmenter
from mural_auto_segmenter import DEFAULT_CHECKPOINT, probability_regions
from training.evaluate_auto_area_filter import ROOT
from training.evaluate_auto_workflow import Region, SAM_WEIGHTS, components, iou_matrix, match, ratio, read_cohort, write_csv
from training.evaluate_mural import file_digest
from training.finetune_mural import write_json


OUT = Path("train_logs/mural_auto_v1/false_positive_experiment")
COHORTS = {"east_test": None, "west_pilot": None, "west_controls": None,
           "fixed_02": Path("mural_dataset_west/fixed_02"),
           "141122-0144": Path("mural_dataset_external/141122-0144")}
FEATURES = ["log_area", "log_long_to_short", "bounding_box_fill", "border_sides",
            "unet_mean", "unet_std", "unet_foreground_support", "unet_local_contrast",
            "lab_L_mean", "lab_a_mean", "lab_b_mean", "lab_L_std", "lab_a_std", "lab_b_std",
            "lab_L_local_contrast", "lab_a_local_contrast", "lab_b_local_contrast"]
GRID = [i / 20 for i in range(20)]
RETAIN = .95
PARAMETERS = dict(max_iter=100, learning_rate=.07, max_leaf_nodes=8, min_samples_leaf=20,
                  l2_regularization=2., early_stopping=False, random_state=42)


@dataclass
class Tile:
    name: str
    pixels: int
    target_pixels: int
    target_labels: list
    areas: np.ndarray
    overlap: np.ndarray
    scores: np.ndarray
    features: np.ndarray


def extract_tile(segmenter, path, entries):
    rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    regions = components(segmenter.predict(rgb))
    prob = np.empty((h, w), np.float32)
    unet = segmenter.unet
    for region, values in probability_regions(unet.model, rgb, unet.device):
        prob[region] = values
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    local_color = lab - cv2.blur(lab, (31, 31))
    local_prob = prob - cv2.blur(prob, (31, 31))
    targets = [Region(s.x, s.y, s.mask.astype(bool), int(s.mask.sum())) for _, s in entries]
    truth = np.zeros((h,w), bool)
    for target in targets:
        target.paste(truth)
    features, overlap = [], []
    for reg in regions:
        rh, rw = reg.mask.shape
        box = np.s_[reg.y:reg.y+rh, reg.x:reg.x+rw]
        confidence = prob[box][reg.mask]
        colors = lab[box][reg.mask]
        border = sum((reg.x == 0, reg.y == 0, reg.x+rw == w, reg.y+rh == h))
        features.append([np.log1p(reg.area), np.log(max(rw, rh)/min(rw, rh)), reg.area/(rw*rh), border,
                         confidence.mean(), confidence.std(), (confidence >= unet.threshold).mean(),
                         local_prob[box][reg.mask].mean(), *colors.mean(axis=0), *colors.std(axis=0),
                         *local_color[box][reg.mask].mean(axis=0)])
        overlap.append(np.count_nonzero(truth[box] & reg.mask))
    return Tile(path.as_posix(), h*w, int(truth.sum()), [s.name for _, s in entries],
                np.array([r.area for r in regions], dtype=int), np.array(overlap, dtype=int),
                iou_matrix(targets, regions), np.asarray(features, np.float64).reshape(-1,len(FEATURES)))


def collect(model, name, batch=None):
    inputs, sources, manifest = read_cohort("batch" if batch is not None else name, batch)
    tiles = []
    for i, (path, entries) in enumerate(inputs.items(), 1):
        tiles.append(extract_tile(model, path, entries))
        if i % 20 == 0:
            print(f"{name}: {i}/{len(inputs)} tiles", flush=True)
    return tiles, {"manifest":str(manifest), "manifest_sha256":file_digest(manifest), "images":sources}


def score(tiles, keep):
    rows = []
    for tile, include in zip(tiles, keep, strict=True):
        pred = int(tile.areas[include].sum())
        common = int(tile.overlap[include].sum())
        columns = tile.scores[:, include]
        row = dict(image=tile.name, pixels=tile.pixels, instances=len(tile.target_labels),
                   candidates=int(include.sum()), gt_pixels=tile.target_pixels, pred_pixels=pred,
                   intersection=common, union=tile.target_pixels+pred-common,
                   cracks=tile.target_labels.count("crack"))
        for t in (.5, .7):
            pairs = match(columns, t)
            pct = int(t*100)
            row[f"tp{pct}"] = len(pairs)
            row[f"crack_tp{pct}"] = sum(tile.target_labels[i] == "crack" for i in pairs)
        rows.append(row)
    totals = {k:sum(r[k] for r in rows) for k in rows[0] if k != "image"}
    healthy = [r for r in rows if not r["instances"]]
    totals.update(tiles=len(rows), pixel_iou=ratio(totals["intersection"],totals["union"]),
                  fp_fraction=(totals["pred_pixels"]-totals["intersection"])/totals["pixels"],
                  healthy_tiles=len(healthy), healthy_candidates=sum(r["candidates"] for r in healthy),
                  healthy_fp_fraction=ratio(sum(r["pred_pixels"] for r in healthy), sum(r["pixels"] for r in healthy)))
    for t in (50,70):
        totals[f"recall{t}"] = ratio(totals[f"tp{t}"],totals["instances"])
        totals[f"precision{t}"] = ratio(totals[f"tp{t}"],totals["candidates"])
    return totals, rows


def probabilities(tiles, model):
    return [model.predict_proba(t.features)[:,1] if len(t.features) else np.empty(0) for t in tiles]


def check_archive(name, source, rows):
    stage = "auto_only" if name == "east_val" else "workflow"
    folder = ROOT / stage / name
    summary = json.loads((folder/"summary.json").read_bytes())
    if summary["images"] != source["images"] or summary["manifest_sha256"] != source["manifest_sha256"]:
        raise ValueError(f"Source mismatch for {name}")
    archived = {t["image"]:t for t in json.loads((folder/"tiles.json").read_bytes())}
    if set(archived) != {r["image"] for r in rows}:
        raise ValueError(f"Tile list differs from the frozen {name} evaluation")
    for r in rows:
        old = archived[r["image"]]
        expected = old["auto"]
        if (r["instances"] != old["instances"] or r["candidates"] != expected["predictions"]
                or any(r[k] != expected[k] for k in ("intersection","union","gt_pixels","pred_pixels","tp50","tp70"))):
            raise ValueError(f"Zero-cutoff score differs from the frozen baseline: {r['image']}")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    segmenter = SAMProposalSegmenter()
    train, train_sources = collect(segmenter, "east_train")
    x = np.concatenate([t.features for t in train])
    y = np.concatenate([2*t.overlap >= t.areas for t in train])
    model = HistGradientBoostingClassifier(**PARAMETERS)
    model.fit(x, y)
    model_path = args.out / "filter.joblib"
    joblib.dump(model, model_path)
    val, val_sources = collect(segmenter, "east_val")
    probs = probabilities(val, model)
    validation = []
    for threshold in GRID:
        totals, rows = score(val, [p>=threshold for p in probs])
        if threshold == 0:
            check_archive("east_val", val_sources, rows)
        validation.append(dict(threshold=threshold, **totals))
    eligible = [r for r in validation if all(r[k] >= RETAIN*validation[0][k] for k in ("tp50","tp70"))]
    best = max(eligible, key=lambda r:(r["pixel_iou"],r["precision50"],-r["threshold"]))
    threshold = best["threshold"]
    selection_file = args.out/"selection.json"
    selection = dict(protocol="Exploratory, designed after previous west/external baseline results. "
                     "Fit the component classifier using east TRAIN only. Positive target when >=50% of its pixels "
                     "are covered by the reference disease union. Unweighted, one training example per component. "
                     "East validation selects the cutoff maximizing pooled pixel IoU, retaining >=95% of baseline "
                     "one-to-one TP at BOTH .50 and .70, tie-breaking on precision@.50 then smaller cutoff.",
                     features=FEATURES, local_window_pixels=31, parameters=PARAMETERS, grid=GRID,
                     train_tiles=len(train), train_candidates=len(y), train_positive_candidates=int(y.sum()),
                     validation_tiles=len(val), threshold=threshold, validation=validation,
                     training_source=train_sources, validation_source=val_sources, model_sha256=file_digest(model_path),
                     sklearn_version=sklearn.__version__, torch_version=torch.__version__, code_sha256=file_digest(Path(__file__)),
                     weights={str(p):file_digest(Path(p)) for p in (DEFAULT_CHECKPOINT,SAM_WEIGHTS)})
    write_json(selection_file, selection)
    print(f"Frozen cutoff {threshold}, validation IoU {best['pixel_iou']:.5f}", flush=True)
    # Reload the finalized artifact before looking at any evaluation cohort.
    model = joblib.load(model_path)
    threshold = json.loads(selection_file.read_bytes())["threshold"]
    summary, detail, provenance = [], [], {}
    for name, batch in COHORTS.items():
        tiles, source = collect(segmenter, name, batch)
        pred = probabilities(tiles, model)
        provenance[name] = source
        for setting, keep in (
            ("unfiltered", [np.ones(t.areas.size, bool) for t in tiles]),
            ("area64", [t.areas >= 64 for t in tiles]),
            ("learned", [p >= threshold for p in pred]),
        ):
            totals, rows = score(tiles, keep)
            if setting=="unfiltered":
                check_archive(name, source, rows)
            summary.append(dict(cohort=name, setting=setting, **totals))
            detail.extend(dict(cohort=name, setting=setting, **r) for r in rows)
        print(f"Scored {name}", flush=True)
    write_csv(args.out/"per_tile.csv",detail)
    write_csv(args.out/"metrics.csv",summary)
    write_json(args.out/"evaluation.json",dict(selection_sha256=file_digest(selection_file), reports=summary, sources=provenance))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
