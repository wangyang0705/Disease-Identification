"""Compare frozen native-resolution zero-click models on identical annotated tiles."""

import argparse
import json
from functools import lru_cache
from pathlib import Path
from statistics import mean, stdev

import cv2
import torch

from mural_auto_segmenter import MuralAutoSegmenter
from training.evaluate_auto_workflow import (
    PROTOCOL, SAM_WEIGHTS, evaluate_tile, ratio, read_cohort, write_csv,
)
from training.evaluate_mural import file_digest
from training.finetune_mural import write_json


ROOT = Path("train_logs/mural_multiseed_v1")
OUT = ROOT / "evaluation"
ARCHIVE = Path("train_logs/mural_auto_v1/evaluation")
SEEDS = (42, 43, 44)
METHODS = ("unet", "independent", "sam-proposals")
COHORTS = ("east_val", "east_test", "west_pilot", "west_controls", "fixed_02", "141122-0144")
BATCH = {"fixed_02": Path("mural_dataset_west/fixed_02"),
         "141122-0144": Path("mural_dataset_external/141122-0144")}
RATES = ("pixel_iou", "recall50", "precision50", "f1_50", "recall70", "precision70", "f1_70",
         "healthy_fp_fraction", "fp_fraction")


@lru_cache(None)
def digest(path):
    return file_digest(Path(path))


def checkpoint_path(method, seed):
    if method == "independent":
        return Path("train_logs/mural_multiseed/independent") / f"seed_{seed}" / "weights.pth"
    if seed == 42:
        return Path("train_logs/mural_auto_v1/weights.pth")
    return ROOT / "unet" / f"seed_{seed}" / "weights.pth"


def archive_files(method, cohort):
    mode = "auto_only" if cohort == "east_val" else "workflow"
    return ARCHIVE / method / mode / cohort


def summarize_tiles(tiles):
    healthy = [t for t in tiles if not t["instances"]]
    n = sum(t["instances"] for t in tiles)
    candidates = sum(t["auto"]["predictions"] for t in tiles)
    pixels = sum(t["pixels"] for t in tiles)
    sums = {k: sum(t["auto"][k] for t in tiles) for k in ("pred_pixels", "intersection", "union", "gt_pixels")}
    healthy_area = sum(t["auto"]["pred_pixels"] for t in healthy)
    healthy_pixels = sum(t["pixels"] for t in healthy)
    results = dict(tiles=len(tiles), instances=n, candidates=candidates, pixels=pixels, **sums,
                   pixel_iou=ratio(sums["intersection"], sums["union"]),
                   healthy_tiles=len(healthy), healthy_fp_pixels=healthy_area, healthy_pixels=healthy_pixels,
                   healthy_fp_fraction=ratio(healthy_area, healthy_pixels),
                   fp_fraction=ratio(sums["pred_pixels"]-sums["intersection"], pixels))
    for cutoff in (50, 70):
        tp = sum(t["auto"][f"tp{cutoff}"] for t in tiles)
        results.update({f"tp{cutoff}": tp, f"recall{cutoff}": ratio(tp, n),
                        f"precision{cutoff}": ratio(tp, candidates), f"f1_{cutoff}": ratio(2*tp, n+candidates)})
    return results


def simplify_instances(records):
    keys = ("image", "target", "label", "gt_pixels", "auto_50", "auto_70")
    return [{k: row[k] for k in keys} for row in records]


def archive_seed42(model, method, cohort, inputs, raw, checkpoint):
    directory = archive_files(method, cohort)
    summary = json.loads((directory/"summary.json").read_bytes())
    paths = [directory/f for f in ("summary.json", "tiles.json", "instances.json")]
    hashes = summary["sha256"].values()
    if summary["images"] != raw or digest(checkpoint) not in hashes:
        raise ValueError(f"Archive inputs or checkpoint differ: {directory}")
    if method == "sam-proposals" and digest(SAM_WEIGHTS) not in hashes:
        raise ValueError(f"Different SAM checkpoint: {directory}")
    rows = json.loads(paths[1].read_bytes())
    tiles = [{k: row[k] for k in ("image", "pixels", "instances", "auto")} for row in rows]
    records = simplify_instances(json.loads(paths[2].read_bytes()))
    if [t["image"] for t in tiles] != [p.as_posix() for p in inputs]:
        raise ValueError(f"Archived tile order/identity differs: {directory}")
    if sum(t["instances"] for t in tiles) != len(records):
        raise ValueError(f"Missing archived instances: {directory}")
    # Repeat the first tile per cohort via the live normal entry point, and compare
    # all archived stage counts in aggregate, before accepting the historical run.
    first_path = next(iter(inputs))
    replay, cases = evaluate_tile(first_path, inputs[first_path], model, None)
    if replay != tiles[0] or simplify_instances([dict(image=first_path.as_posix(), **i) for i in cases]) != [
            r for r in records if r["image"] == first_path.as_posix()]:
        raise ValueError(f"Seed-42 parity failed: {first_path}")
    stats, old = summarize_tiles(tiles), summary["results"]["auto"]
    if (stats["pixel_iou"], stats["candidates"], stats["tp50"], stats["tp70"]) != (
            old["micro_pixel_iou"], old["predicted_instances"], old["thresholds"][1]["true_positive"],
            old["thresholds"][2]["true_positive"]):
        raise ValueError(f"Archive aggregation differs: {directory}")
    return tiles, records, {str(p):digest(p) for p in paths}


@lru_cache(None)
def cohort_inputs(name):
    return read_cohort("batch" if name in BATCH else name, BATCH.get(name))


@torch.inference_mode()
def evaluate(method, seed):
    checkpoint = checkpoint_path(method, seed)
    metrics = checkpoint.with_name("metrics.json")
    training = json.loads(metrics.read_bytes())
    if seed != training["seed"] or digest(checkpoint) != training["checkpoint_sha256"]:
        raise ValueError(f"Training seed or checkpoint digest mismatch: {checkpoint}")
    if method == "independent":
        from training.independent_mural_baseline import IndependentSegmenter
        model = IndependentSegmenter(checkpoint)
    elif method == "unet":
        model = MuralAutoSegmenter(checkpoint)
    else:
        from mural_auto_proposals import SAMProposalSegmenter
        model = SAMProposalSegmenter()
        if seed != 42:
            model.unet = MuralAutoSegmenter(checkpoint)
    implementation = [Path(__file__), Path("training/evaluate_auto_workflow.py"),
                      Path("training/evaluate_west_pilot.py"), Path("training/finetune_mural.py"),
                      Path("mural_auto_segmenter.py")]
    if method == "independent":
        implementation.append(Path("training/independent_mural_baseline.py"))
    if method == "sam-proposals":
        implementation.extend([Path("mural_auto_proposals.py"), Path("sam2_segmenter.py"), SAM_WEIGHTS])
        frozen = json.loads(Path("train_logs/mural_decoder_v1/comparison.json").read_bytes())["deployment"]["sha256"]
        if digest(SAM_WEIGHTS) != frozen:
            raise ValueError("Unexpected interactive SAM state")
    provenance = dict(method=method, seed=seed, checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint),
                      metrics_sha256=digest(metrics), best_epoch=training["best_epoch"],
                      backbone_description=training["architecture"], protocol=PROTOCOL["instance_matching"],
                      implementation={str(p): digest(p) for p in implementation}, torch=torch.__version__)
    directory = OUT / method / f"seed_{seed}"
    directory.mkdir(exist_ok=True, parents=True)
    for cohort in COHORTS:
        inputs, files, manifest = cohort_inputs(cohort)
        output = directory / f"{cohort}.json"
        meta = dict(**provenance, cohort=cohort, images=files, manifest_sha256=digest(manifest))
        if output.exists() and json.loads(output.read_bytes())["metadata"] == meta:
            continue
        archive = {}
        if seed == 42 and method != "independent":
            tiles, records, archive = archive_seed42(model, method, cohort, inputs, files, checkpoint)
        else:
            tiles, records = [], []
            for path, entries in inputs.items():
                tile, items = evaluate_tile(path, entries, model, None)
                tiles.append(tile)
                records.extend(dict(image=path.as_posix(), **item) for item in items)
            records = simplify_instances(records)
        write_json(output, dict(metadata=meta, seed42_archive_sha256=archive, metrics=summarize_tiles(tiles),
                                tiles=tiles, instances=records))
        print(f"{method} seed {seed}, {cohort}: {len(tiles)} tiles complete", flush=True)


def summarize_runs():
    per_seed, per_class, tiles_csv, inventory, ref = [], [], [], [], {}
    for method in METHODS:
        for seed in SEEDS:
            pilot = []
            for cohort in COHORTS:
                path = OUT / method / f"seed_{seed}" / f"{cohort}.json"
                data = json.loads(path.read_bytes())
                m = data["metadata"]
                if (m["method"], m["seed"], m["cohort"]) != (method, seed, cohort):
                    raise ValueError(f"Invalid run identity: {path}")
                cohort_reference = (m["manifest_sha256"], m["images"])
                if ref.setdefault(cohort, cohort_reference) != cohort_reference:
                    raise ValueError(f"Different cases across training seeds: {path}")
                stats = summarize_tiles(data["tiles"])
                if stats != data["metrics"]:
                    raise ValueError(f"Corrupted counts: {path}")
                info = dict(method=method, seed=seed, cohort=cohort)
                per_seed.append(dict(**info, **stats))
                for tile in data["tiles"]:
                    s = tile["auto"]
                    tiles_csv.append(dict(**info, image=tile["image"], targets=tile["instances"],
                                          tp50=s["tp50"], tp70=s["tp70"], predictions=s["predictions"],
                                          gt_pixels=s["gt_pixels"], pred_pixels=s["pred_pixels"],
                                          intersection=s["intersection"], union=s["union"], image_pixels=tile["pixels"]))
                if cohort in ("west_pilot", "west_controls"):
                    pilot.extend(data["tiles"])
                for label in ("water_stain", "paint_peeling", "plaster_peeling", "mud_stain", "crack"):
                    subset = [r for r in data["instances"] if r["label"] == label]
                    counts = {f"tp{t}": sum(r[f"auto_{t}"] is not None for r in subset) for t in (50,70)}
                    per_class.append(dict(**info, label=label, targets=len(subset), **counts))
                inventory.append(dict(**info, report=str(path), report_sha256=digest(path),
                                      checkpoint=m["checkpoint"], checkpoint_sha256=m["checkpoint_sha256"]))
            per_seed.append(dict(method=method, seed=seed, cohort="west_pilot_including_controls", **summarize_tiles(pilot)))
    groups = []
    for method in METHODS:
        for cohort in (*COHORTS,"west_pilot_including_controls"):
            subset = [r for r in per_seed if r["method"]==method and r["cohort"]==cohort]
            row = dict(method=method, cohort=cohort, seeds=len(subset), tiles=subset[0]["tiles"],
                       instances=subset[0]["instances"], healthy_tiles=subset[0]["healthy_tiles"])
            for key in RATES:
                values = [r[key] for r in subset if r[key] is not None]
                if values and len(values) != len(SEEDS):
                    raise ValueError(f"Metric undefined for only some seeds: {method}/{cohort}/{key}")
                row[f"{key}_mean"] = mean(values) if values else None
                row[f"{key}_sd"] = stdev(values) if values else None
            groups.append(row)
    write_csv(OUT/"per_seed.csv", per_seed)
    write_csv(OUT/"aggregate.csv", groups)
    write_csv(OUT/"per_tile.csv", tiles_csv)
    write_csv(OUT/"by_class.csv", per_class)
    # This order prefers standalone U-Net for ties (original comparator), then
    # independent standalone model, then the two-model proposal pipeline.
    validation = sorted([r for r in per_seed if r["cohort"]=="east_val"],
                        key=lambda r:(-r["recall70"],-r["precision50"],METHODS.index(r["method"]),r["seed"]))
    families = sorted([r for r in groups if r["cohort"]=="east_val"],
                      key=lambda r:(-r["recall70_mean"],-r["precision50_mean"],METHODS.index(r["method"])))
    pixel_winner = max(validation, key=lambda r:r["pixel_iou"])
    write_csv(OUT/"validation.csv",validation)
    write_json(OUT/"ranking.json",dict(
        protocol="Rank only by east validation lesion recall at IoU .70, then precision at .50, then simpler "
                 "standalone model. Report pooled pixel IoU separately; lower seed breaks any remaining tie. "
                 "Family ranks use three-seed means. Sample SD uses ddof=1 over three training runs on identical "
                 "images, not independent walls or extra lesions. Seed changes only the disease segmentation "
                 "backbone model; same original SAM LoRA+decoder checkpoint for every proposal run. "
                 "The 16-image pilot combination includes its selected 12 and the archived four controls.",
        seeds=SEEDS, frozen_sam_sha256=digest(SAM_WEIGHTS), individual_validation_winner=validation[0],
        pooled_pixel_validation_winner=pixel_winner, validation_family_ranking=families,
        artifacts=inventory))
    print("Eastern validation winner:",validation[0]["method"],validation[0]["seed"],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.summarize:
        summarize_runs()
    elif args.method and args.seed:
        evaluate(args.method,args.seed)
    else:
        parser.error("Choose --method with --seed, or --summarize")


if __name__ == "__main__":
    main()
