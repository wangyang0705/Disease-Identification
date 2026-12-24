"""Compute paired tile-bootstrap estimates from saved automatic and corrected masks."""

import argparse
import json
from pathlib import Path

import numpy as np

from training.evaluate_mural import file_digest
from training.finetune_mural import write_json


METRICS = {
    "instance_recall50": ("tp50", "instances"),
    "instance_recall70": ("tp70", "instances"),
    "instance_precision50": ("tp50", "predictions"),
    "micro_pixel_iou": ("intersection", "union"),
}


def paired_change(rows, numerator, denominator, indices):
    def paired_ratio(stage, sample):
        numer = np.array([row[stage][numerator] for row in rows])
        denom = np.array([row[denominator] if denominator == "instances" else row[stage][denominator]
                          for row in rows])
        num, den = numer[sample].sum(axis=-1), denom[sample].sum(axis=-1)
        return np.divide(num, den, out=np.full(np.shape(den), np.nan), where=den > 0)

    all_rows = np.arange(len(rows))
    a, b = (float(paired_ratio(stage, all_rows)) for stage in ("auto", "corrected"))
    bootstrap = paired_ratio("corrected", indices) - paired_ratio("auto", indices)
    valid = bootstrap[np.isfinite(bootstrap)]
    return dict(automatic=a, corrected=b, change=b-a,
                paired_tile_ci95=np.quantile(valid, [.025, .975]).tolist(), valid_replicates=len(valid))


def west_sampling_comparison(folder):
    """Compare observed tile cohorts, including the pilot's archived healthy controls."""
    paths = {name: folder / name / "tiles.json" for name in ("west_pilot", "west_controls", "fixed_02")}
    pilot, controls, fixed = (json.loads(path.read_bytes()) for path in paths.values())
    if any(r["instances"] for r in controls) or any(not r["instances"] for r in pilot):
        raise ValueError("Expected a positive pilot cohort and archived healthy controls")
    cohorts = {
        "pilot_all": pilot + controls,
        "fixed_all": fixed,
        "pilot_positive": pilot,
        "fixed_positive": [r for r in fixed if r["instances"]],
    }
    report = dict(
        protocol="Each ratio pools counts over sampled tiles within a cohort. The first cohort includes "
                 "the replaced healthy tiles and the later visibly abnormal replacements. Distinct "
                 "sampling schemes and class distributions limit interpretation of differences. "
                 "Fixed-cohort intervals use paired tile resampling with replacement within this wall.",
        inputs_sha256={name: file_digest(path) for name, path in paths.items()},
        cohorts={}, bootstrap_replicates=10000, seed=42,
    )
    for name, rows in cohorts.items():
        counts = dict(tiles=len(rows), healthy_tiles=sum(not r["instances"] for r in rows),
                      instances=sum(r["instances"] for r in rows))
        for stage in ("auto", "corrected"):
            pooled = {key: sum(r[stage][key] for r in rows)
                      for key in ("tp50", "tp70", "predictions", "intersection", "union")}
            counts[stage] = dict(**pooled, micro_pixel_iou=pooled["intersection"] / pooled["union"])
        report["cohorts"][name] = counts
    idx = np.random.default_rng(42).integers(0, len(fixed), (10000, len(fixed)))
    report["fixed_paired_change"] = {name: paired_change(fixed, n, d, idx) for name, (n, d) in METRICS.items()}
    write_json(folder/"fixed_02/sampling_comparison.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--auto-variant", default="unet", choices=("unet", "sam-proposals"))
    parser.add_argument("--west-sampling", action="store_true",
                        help="Compare the west pilot, its healthy controls, and the fixed-position batch")
    args = parser.parse_args()
    folder = Path("train_logs/mural_auto_v1/evaluation") / args.auto_variant / "workflow"
    if args.west_sampling:
        west_sampling_comparison(folder)
        return
    report = dict(protocol="Ratio differences (corrected minus automatic) within a cohort. Sample tiles "
                           "with replacement using the same draw for both stages. Percentile 95% interval. "
                           "This conditions on the available wall and sampled tiles; tiles within a wall "
                           "may overlap, and the pilot was partly selected for visible damage.",
                  replicates=10000, seed=42, cohort={})
    for cohort in ("west_pilot", "east_test"):
        path = folder / cohort / "tiles.json"
        rows = json.loads(path.read_bytes())
        indices = np.random.default_rng(42).integers(0, len(rows), (10000, len(rows)))
        report["cohort"][cohort] = dict(tiles_sha256=file_digest(path),
                                        metrics={name: paired_change(rows, num, den, indices)
                                                 for name, (num, den) in METRICS.items()})
    prior = Path("train_logs/west_pilot_01/current_gui.json")
    previous = json.loads(prior.read_bytes())["finetuned"]["instances"]
    lookup = {(r["image"], tuple(r["shape_indices"])): r for r in previous if r["clicks"] == 3}
    new_path = folder / "west_pilot/instances.json"
    current = json.loads(new_path.read_bytes())
    errors = []
    for r in current:
        if "action" in r:
            earlier = lookup[(Path(r["image"]).name, tuple(r["annotation_shape_indices"]))]
            if earlier["points"] != r["points"] or earlier["labels"] != r["point_labels"]:
                raise ValueError("Current correction prompts differ from archived GUI protocol")
            errors.append(abs(earlier["gui"]["iou"] - r["prompted_iou"]))
    if errors and max(errors) > 1e-9:
        raise ValueError("SAM predictions differ from archived GUI responses")
    report["west_prompt_parity"] = dict(previous_sha256=file_digest(prior), current_sha256=file_digest(new_path),
                                        compared=len(errors), max_absolute_iou_difference=max(errors, default=None))
    write_json(folder/"paired_changes.json", report)
    print(report["cohort"]["west_pilot"]["metrics"], flush=True)


if __name__ == "__main__":
    main()
