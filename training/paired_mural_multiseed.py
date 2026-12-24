"""Paired zero-click method contrasts on the held-out tiles, conditional on fixed trained weights."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


OUT = Path("train_logs/mural_multiseed_v1/evaluation")
EXTERNAL_MANIFEST = Path("mural_dataset_external/141122-0144/tiles.csv")
COHORTS = ("east_test", "fixed_02", "141122-0144")
SEEDS = (42, 43, 44)
PAIRS = (("sam-proposals", "unet"), ("sam-proposals", "independent"), ("independent", "unet"))
METRICS = {
    "recall70": ("tp70", "targets"),
    "precision50": ("tp50", "predictions"),
    "pixel_iou": ("intersection", "union"),
    "fp_fraction": ("false_positive_pixels", "image_pixels"),
}
BOOT_SEED = 20261130
REPEATS = 5000


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def bootstrap_weights(rng, strata):
    # Row zero reproduces the full observed sample. Each bootstrap row retains
    # the original number of tiles per source wall and is shared by all runs.
    weights = np.ones((REPEATS + 1, len(strata)), dtype=np.int64)
    for wall in sorted(set(strata)):
        cols = np.flatnonzero(np.array(strata) == wall)
        weights[1:, cols] = rng.multinomial(len(cols), np.full(len(cols), 1 / len(cols)), size=REPEATS)
    return weights


def pooled_rates(rows, weights):
    counts = {name: weights @ np.array([row[name] for row in rows], dtype=np.int64)
              for name in {column for pair in METRICS.values() for column in pair}}
    rates = {}
    for metric, (numerator, denominator) in METRICS.items():
        den = counts[denominator]
        rates[metric] = np.divide(counts[numerator], den, out=np.full(den.size, np.nan), where=den != 0)
    return rates


def interval_row(cohort, method, reference, seed, metric, difference, tiles, targets):
    draws = difference[1:][np.isfinite(difference[1:])]
    lower, upper = np.percentile(draws, (2.5, 97.5)) if draws.size else (None, None)
    point = difference[0]
    return dict(cohort=cohort, method=method, reference=reference, training_seed=seed, metric=metric,
                tiles=tiles, targets=targets, difference_pp=float(point) if np.isfinite(point) else None,
                ci95_lower_pp=lower, ci95_upper_pp=upper, defined_draws=len(draws), total_draws=REPEATS)


def main():
    source = OUT / "per_tile.csv"
    runs = defaultdict(dict)
    for row in read_csv(source):
        if row["cohort"] not in COHORTS:
            continue
        run = runs[row["cohort"], row["method"], int(row["seed"])]
        if row["image"] in run:
            raise ValueError(f"Duplicate tile in run: {row['image']}")
        counts = {key: int(value) for key, value in row.items() if key not in {"method", "seed", "cohort", "image"}}
        counts["false_positive_pixels"] = counts["pred_pixels"] - counts["intersection"]
        run[row["image"]] = counts

    external_walls = {row["filename"]: Path(row["source"]).stem for row in read_csv(EXTERNAL_MANIFEST)}
    all_rows, strata_report = [], {}
    rng = np.random.default_rng(BOOT_SEED)
    for cohort in COHORTS:
        first = runs[cohort, "unet", 42]
        images = sorted(first)
        if not images:
            raise ValueError(f"Missing reference run: {cohort}")
        walls = [external_walls[Path(im).name] for im in images] if cohort == "141122-0144" else [cohort] * len(images)
        strata_report[cohort] = dict(Counter(walls))
        weights = bootstrap_weights(rng, walls)
        reference_support = [(first[im]["targets"], first[im]["gt_pixels"], first[im]["image_pixels"]) for im in images]
        targets = sum(support[0] for support in reference_support)
        by_run = {}
        for method in sorted({m for pair in PAIRS for m in pair}):
            for seed in SEEDS:
                run = runs[cohort, method, seed]
                if run.keys() != first.keys() or [(run[im]["targets"], run[im]["gt_pixels"], run[im]["image_pixels"])
                                                  for im in images] != reference_support:
                    raise ValueError(f"Unpaired data: {cohort}/{method}/{seed}")
                by_run[method, seed] = pooled_rates([run[im] for im in images], weights)
        for method, reference in PAIRS:
            for metric in METRICS:
                differences = []
                for seed in SEEDS:
                    delta = 100 * (by_run[method, seed][metric] - by_run[reference, seed][metric])
                    differences.append(delta)
                    all_rows.append(interval_row(cohort, method, reference, seed, metric, delta, len(images), targets))
                all_rows.append(interval_row(cohort, method, reference, "mean_42_43_44", metric,
                                             np.mean(differences, axis=0), len(images), targets))
    with (OUT / "paired_bootstrap.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)
    protocol = dict(bootstrap_seed=BOOT_SEED, bootstrap_repeats=REPEATS, units="percentage points, method minus reference",
                    stratified_tile_counts=strata_report, training_seeds=SEEDS,
                    per_tile_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    external_wall_manifest_sha256=hashlib.sha256(EXTERNAL_MANIFEST.read_bytes()).hexdigest(),
                    interpretation="Within each wall, sample tiles with replacement, with identical draws for all "
                    "methods and training seeds. Compute the pooled ratio separately per method on each draw. "
                    "Fixed-seed mean rows average the three paired training-seed differences within each draw. "
                    "Intervals are per-contrast percentile intervals conditional on these checkpoints, tiles and "
                    "walls. They do not quantify variation across training initializations or new buildings. "
                    "Intervals are unadjusted for multiple comparisons and spatial correlations between tiles. "
                    "Use defined_draws for ratios with a zero denominator. For fp_fraction smaller is better.")
    (OUT / "paired_bootstrap_protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(all_rows)} paired interval rows across {len(COHORTS)} cohorts")


if __name__ == "__main__":
    main()
