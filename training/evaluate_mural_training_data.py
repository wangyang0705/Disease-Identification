"""Score paired original/experimental automatic segmenters on building A with the predeclared gate."""

import argparse
from functools import lru_cache
from pathlib import Path
from statistics import mean

import cv2
import torch

from mural_auto_proposals import SAMProposalSegmenter
from mural_auto_segmenter import MuralAutoSegmenter
from training.evaluate_auto_workflow import SAM_WEIGHTS, evaluate_tile, read_cohort, write_csv
from training.evaluate_mural_multiseed import OUT as ARCHIVE, SEEDS, checkpoint_path, simplify_instances, summarize_tiles
from training.experiment_mural_training_data import OUT, read
from training.finetune_mural import write_json
from training.train_mural_auto import digest


@lru_cache(None)
def sha(path):
    return digest(path)


@lru_cache(None)
def cohort_inputs(cohort):
    return read_cohort(cohort, None)


def indicators(tiles, cases):
    stats = summarize_tiles(tiles)
    stats["fp_pixels"] = stats["pred_pixels"] - stats["intersection"]
    stats["by_class"] = {}
    for label in sorted({r["label"] for r in cases}):
        group = [r for r in cases if r["label"] == label]
        stats["by_class"][label] = dict(n=len(group), **{f"tp{limit}": sum(r[f"auto_{limit}"] is not None
                                                      for r in group) for limit in (50, 70)})
    return stats


@torch.inference_mode()
def compare(folder, seed, cohort, method, model, original, training):
    inputs, references, manifest = cohort_inputs(cohort)
    archive_path = ARCHIVE / method / f"seed_{seed}" / f"{cohort}.json"
    data = read(archive_path)
    meta = data["metadata"]
    old_path = checkpoint_path("unet", seed)
    if ((meta["images"], meta["manifest_sha256"], meta["checkpoint_sha256"], meta["seed"]) !=
            (references, sha(manifest), sha(old_path), seed)):
        raise ValueError("Archived references/weights/seed differ")
    if method == "sam-proposals" and sha(SAM_WEIGHTS) not in meta["implementation"].values():
        raise ValueError("Automatic proposal SAM differs from its baseline")
    path, entries = next(iter(inputs.items()))
    first, base_rows = evaluate_tile(path, entries, original, None)
    if first != data["tiles"][0] or simplify_instances([dict(image=first["image"], **r) for r in base_rows]) != [
            r for r in data["instances"] if r["image"] == first["image"]]:
        raise ValueError(f"First-tile original replay differs ({seed} {method} {cohort})")
    expected = {Path(r["image"]).as_posix(): r for r in training["validation"]["tiles"]}
    tiles, cases = [], []
    for path, entries in inputs.items():
        tile, rows = evaluate_tile(path, entries, model, None)
        if method == "unet" and cohort == "east_val":
            expected_tile = expected[path.as_posix()]
            if (tile["auto"]["pred_pixels"], tile["auto"]["intersection"]) != (
                    expected_tile["predicted_area"], expected_tile["intersection"]):
                raise ValueError(f"Checkpoint validation output differs from training: {path}")
        tiles.append(tile)
        cases.extend(dict(image=path.as_posix(), **r) for r in rows)
    unique = ("image", "target", "label", "gt_pixels")
    if [[r[k] for k in unique] for r in cases] != [[r[k] for k in unique] for r in data["instances"]]:
        raise ValueError("Changed instance order, reference label, or target area")
    original_stats, trial_stats = indicators(data["tiles"], data["instances"]), indicators(tiles, cases)
    output = dict(method=method, seed=seed, cohort=cohort, baseline=original_stats, trial=trial_stats,
                  tiles=tiles, instances=cases, original_archive=archive_path.as_posix(), original_sha256=sha(archive_path),
                  manifest_sha256=sha(manifest), checkpoint_sha256=training["checkpoint_sha256"],
                  evaluation_sha256=sha(Path(__file__)), paired_original_first_tile_verified=True)
    write_json(folder / f"{method}_{cohort}.json", output)
    print(f"{cohort} seed={seed} {method} FP={trial_stats['fp_pixels']} "
          f"TP50={trial_stats['tp50']} TP70={trial_stats['tp70']} by class={trial_stats['by_class']}", flush=True)


def passed(base, trial):
    return (trial["crack_tp50"] >= base["crack_tp50"] + 1 - 1e-9 and
            trial["tp70"] >= .95 * base["tp70"] and trial["fp_pixels"] <= base["fp_pixels"])


def summarize(arm, cohorts):
    directory = OUT / arm
    rows, per_class, by_tile = [], [], []
    for seed in SEEDS:
        folder = directory / f"seed_{seed}"
        for method in ("unet", "sam-proposals"):
            for cohort in cohorts:
                report = read(folder / f"{method}_{cohort}.json")
                for setting in ("baseline", "trial"):
                    stats = report[setting]
                    classes = stats["by_class"]
                    key = dict(seed=seed, method=method, cohort=cohort, setting=setting)
                    rows.append(dict(**key, **{k:v for k,v in stats.items() if k != "by_class"},
                                     crack_tp50=classes.get("crack", {}).get("tp50", 0)))
                    per_class.extend(dict(**key, label=label, **v) for label, v in classes.items())
                    tiles = report["tiles"] if setting == "trial" else read(report["original_archive"])["tiles"]
                    by_tile.extend(dict(**key, image=t["image"], targets=t["instances"], **t["auto"]) for t in tiles)
    write_csv(directory / "per_seed.csv", rows)
    write_csv(directory / "per_class.csv", per_class)
    write_csv(directory / "per_tile.csv", by_tile)
    primary = [r for r in rows if (r["method"], r["cohort"]) == ("sam-proposals", "east_val")]
    eligible, arms = [], {}
    for setting in ("baseline", "trial"):
        seeds = [r for r in primary if r["setting"] == setting]
        arms[setting] = {k: mean(r[k] for r in seeds) for k in ("crack_tp50", "tp70", "fp_pixels")}
    for seed in SEEDS:
        baseline, candidate = [r for r in primary if r["seed"] == seed]
        if passed(baseline, candidate):
            eligible.append(candidate)
    chosen = None
    if passed(arms["baseline"], arms["trial"]) and eligible:
        best = max(eligible, key=lambda r:(r["crack_tp50"], r["tp70"], -r["fp_pixels"], -r["seed"]))
        chosen = best["seed"]
    ckpt = directory / f"seed_{chosen}" / "weights.pth" if chosen is not None else None
    write_json(directory / "validation_gate.json", dict(
        arm=arm, validation_cohort="east_val", stage="sam-proposals", passed=chosen is not None, selected_seed=chosen,
        checkpoint=ckpt.as_posix() if ckpt else None, checkpoint_sha256=sha(ckpt) if ckpt else None,
        sam_checkpoint=SAM_WEIGHTS.as_posix(), sam_checkpoint_sha256=sha(SAM_WEIGHTS),
        protocol_sha256=sha(OUT/"protocol.md"), per_seed_sha256=digest(directory/"per_seed.csv"),
        eligible_seeds=[r["seed"] for r in eligible], three_seed_means=arms,
        additional_reviewed_training_data=arm == "extra_reviewed"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("existing_targeted", "extra_reviewed"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    pipe = SAMProposalSegmenter()
    old_pipe = SAMProposalSegmenter(sam=pipe.sam)
    cohorts = ("east_val", "west_controls")
    for seed in SEEDS:
        folder = OUT / args.arm / f"seed_{seed}"
        config = read(folder / "metrics.json")
        if (config["seed"], config["checkpoint_sha256"]) != (seed, sha(folder / "weights.pth")):
            raise ValueError("Experimental weights do not match selected epoch")
        pipe.unet = MuralAutoSegmenter(folder / "weights.pth")
        old_pipe.unet = MuralAutoSegmenter(checkpoint_path("unet", seed))
        for name, model, old in (("unet", pipe.unet, old_pipe.unet), ("sam-proposals", pipe, old_pipe)):
            for cohort in cohorts:
                compare(folder, seed, cohort, name, model, old, config)
    summarize(args.arm, cohorts)


if __name__ == "__main__":
    main()
