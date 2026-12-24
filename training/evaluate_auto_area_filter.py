"""Explore filtering small automatic components with an east-validation-only threshold selection."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from mural_auto_proposals import SAMProposalSegmenter
from training.evaluate_auto_workflow import evaluate_tile, ratio, read_cohort, write_csv
from training.evaluate_mural import file_digest
from training.finetune_mural import write_json


ROOT = Path("train_logs/mural_auto_v1/evaluation/sam-proposals")
OUT = ROOT / "exploratory_area_filter"
CANDIDATES = (1, 4, 16, 64, 256, 1024, 4096)


class AreaFilteredDraft:
    def __init__(self, mask):
        _, self.labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        self.areas = stats[:, cv2.CC_STAT_AREA]
        self.threshold = 1

    def predict(self, image):
        if image.shape[:2] != self.labels.shape:
            raise ValueError("Draft/image dimensions differ")
        retain = self.areas >= self.threshold
        retain[0] = False
        return retain[self.labels]


def cohort_metrics(tiles, records):
    stats = [t["auto"] for t in tiles]
    sums = {key:sum(t[key] for t in stats) for key in
            ("predictions", "pred_pixels", "intersection", "union", "tp50", "tp70")}
    n = sum(t["instances"] for t in tiles)
    pixels = sum(t["pixels"] for t in tiles)
    fp_area = sums["pred_pixels"]-sums["intersection"]
    crack = [r for r in records if r["label"] == "crack"]
    small_crack = [r for r in crack if r["gt_pixels"] <= 1024]
    result = dict(tiles=len(tiles), instances=n, candidates=sums["predictions"],
                  nonempty_tiles=sum(t["predictions"]>0 for t in stats),
                  fp_pixels=fp_area, fp_fraction=fp_area/pixels, pixel_iou=ratio(sums["intersection"],sums["union"]))
    for t in (50,70):
        tp = sums[f"tp{t}"]
        key = f"auto_{t}"
        result.update({f"tp{t}":tp, f"recall{t}":ratio(tp,n), f"precision{t}":ratio(tp,sums["predictions"]),
                       f"fp{t}":sums["predictions"]-tp, f"crack_tp{t}":sum(r[key] is not None for r in crack),
                       f"small_crack_tp{t}":sum(r[key] is not None for r in small_crack)})
    return dict(**result, cracks=len(crack), cracks_le1024=len(small_crack))


def score(cohort, thresholds, model, batch=None):
    name = batch.name if batch is not None else cohort
    archive = ROOT / ("auto_only" if cohort=="east_val" else "workflow") / name
    old_tiles = {t["image"]:t for t in json.loads((archive/"tiles.json").read_bytes())}
    old_instances = {(r["image"],r["target"]):r for r in json.loads((archive/"instances.json").read_bytes())}
    if batch is not None:
        summary = json.loads((archive / "summary.json").read_bytes())
        manifest = Path(summary["manifest"])
        if (manifest.resolve() != (batch / "tiles.csv").resolve()
                or file_digest(manifest) != summary["manifest_sha256"]):
            raise ValueError("Batch does not match the evaluated manifest")
        batch = manifest.parent
    inputs, sources, _ = read_cohort(cohort, batch)
    if batch is not None and sources != summary["images"]:
        raise ValueError("Batch annotations or images have changed since evaluation")
    tiles = {t:[] for t in thresholds}
    records = {t:[] for t in thresholds}
    for path, entries in inputs.items():
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        draft = AreaFilteredDraft(model.predict(rgb))
        for t in thresholds:
            draft.threshold = t
            tile, instances = evaluate_tile(path, entries, draft, None)
            if t == 1:
                if tile["auto"] != old_tiles[tile["image"]]["auto"]:
                    raise ValueError(f"Baseline tile mismatch: {path}")
                for r in instances:
                    prior = old_instances[(tile["image"],r["target"])]
                    for key in ("auto_30", "auto_50", "auto_70", "best_auto_iou", "gt_pixels", "label"):
                        if prior[key] != r[key]:
                            raise ValueError(f"Baseline instance mismatch: {path} {r['target']} {key}")
            tiles[t].append(tile)
            records[t].extend(dict(image=tile["image"], **r) for r in instances)
    if len(old_tiles)!=len(inputs) or len(records[1])!=len(old_instances):
        raise ValueError("Baseline cohort coverage changed")
    metrics = [dict(cohort=name, min_pixels=t, **cohort_metrics(tiles[t],records[t])) for t in thresholds]
    if batch is not None:
        for row in metrics:
            healthy = [tile for tile in tiles[row["min_pixels"]] if not tile["instances"]]
            fp_pixels = sum(tile["auto"]["pred_pixels"] for tile in healthy)
            pixels = sum(tile["pixels"] for tile in healthy)
            row.update(healthy_tiles=len(healthy), healthy_pixels=pixels, healthy_fp_pixels=fp_pixels,
                       healthy_fp_fraction=ratio(fp_pixels, pixels),
                       healthy_candidates=sum(tile["auto"]["predictions"] for tile in healthy))
    cracks = [dict(cohort=name, min_pixels=t, image=r["image"], target=r["target"], gt_pixels=r["gt_pixels"],
                   best_iou=r["best_auto_iou"], matched50=r["auto_50"] is not None, matched70=r["auto_70"] is not None)
              for t in thresholds for r in records[t] if r["label"]=="crack"]
    return metrics, cracks


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, help="Apply the archived east validation selection to an evaluated batch")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    model = SAMProposalSegmenter()
    if args.batch is not None:
        selection = OUT / "selection.json"
        selected = json.loads(selection.read_bytes())["selected_min_pixels"]
        thresholds = sorted({1, selected})
        rows, cracks = score("batch", thresholds, model, args.batch)
        dest = ROOT / "workflow" / args.batch.name
        paths = [selection, dest / "summary.json", dest / "tiles.json", dest / "instances.json", Path(__file__)]
        write_json(dest / "area_filter_validation.json", dict(
            protocol="Apply the frozen east validation minimum component area to the automatic stage. "
                     "Areas are in native pixels. Threshold 1 reproduces each archived tile and instance.",
            selected_min_pixels=selected, rows=rows, cracks=cracks,
            sha256={str(path): file_digest(path) for path in paths}))
        write_csv(dest / "area_filter_validation.csv", rows)
        print("Wrote", dest / "area_filter_validation.json", flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    metrics, crack_rows = score("east_val", CANDIDATES, model)
    selected = max(metrics,key=lambda r: (r["tp70"],r["precision50"] or 0,-r["min_pixels"]))["min_pixels"]
    write_json(OUT/"selection.json", dict(grid=CANDIDATES, validation=metrics, selected_min_pixels=selected,
               rule="First maximize validation TP at IoU 0.70, then precision at 0.50, then prefer smaller threshold."))
    print("Selected on east validation:",selected,"pixels",flush=True)
    for name in ("west_pilot", "west_controls"):
        rows, cracks = score(name, sorted({1,selected}), model)
        metrics.extend(rows)
        crack_rows.extend(cracks)
    write_csv(OUT/"metrics.csv",metrics)
    write_csv(OUT/"cracks.csv",crack_rows)
    paths = [Path(__file__), Path("mural_auto_proposals.py"),Path("train_logs/mural_auto_v1/weights.pth"),
             Path("mural_dataset/trained_sam2_model_best.pth"),Path("training/evaluate_auto_workflow.py")]
    inputs = [ROOT/stage/cohort/"summary.json" for stage,cohort in
              (("auto_only","east_val"),("workflow","west_pilot"),("workflow","west_controls"))]
    write_json(OUT/"report.json",dict(selected_min_pixels=selected, experiment="Post hoc after viewing main results. "
               "Filter final 8-connected predicted components by native area (inclusive). All model settings frozen. "
               "FP fraction is pixels outside labeled damage divided by all image pixels. "
               "Small crack stratum corresponds to reference area at most 1024 native pixels. "
               "West cohorts evaluated only at unfiltered and east-selected setting.",
               sha256={str(p):file_digest(p) for p in paths+inputs},rows=metrics,
               baseline_parity="Exact match to original per-tile predictions, pixel counts, TP counts, and "
                               "per-instance best IoU, assignments and IoUs at all three cutoffs on all 44 tiles."))
    print("Wrote",OUT,flush=True)


if __name__ == "__main__":
    main()
