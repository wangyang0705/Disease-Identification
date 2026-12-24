"""Compare two independent tile batches from building B using their locked predictions."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from training.paired_mural_multiseed import (
    BOOT_SEED, EXTERNAL_MANIFEST, METRICS, OUT, REPEATS, SEEDS, bootstrap_weights, pooled_rates, read_csv,
)


RESULTS = OUT.parent / "prospective_16"
METHODS = ("unet", "independent", "sam-proposals")
ENDPOINTS = ("recall70", "precision50", "pixel_iou")


def analyze(rows, manifest, selection, *, intervals):
    sources = {r["filename"]: r["source"] for r in read_csv(manifest)}
    names = sorted(sources)
    walls = [sources[name] for name in names]
    weights = (bootstrap_weights(np.random.default_rng(BOOT_SEED), walls) if intervals
               else np.ones((1, len(walls)), dtype=np.int64))
    grouped = {}
    keys = {k for pair in METRICS.values() for k in pair} | {"gt_pixels", "pred_pixels"}
    for row in rows:
        image = Path(row["image"]).name
        if row.get("wall", sources[image]) != sources[image]:
            raise ValueError(f"Wall mismatch for {image}")
        row["false_positive_pixels"] = int(row["pred_pixels"]) - int(row["intersection"])
        run = grouped.setdefault((row["method"], int(row["seed"])), {})
        if image in run:
            raise ValueError(f"Duplicate tile {image}")
        run[image] = {key: int(row[key]) for key in keys}
    distributions, family_rows = {}, []
    support = []
    for method in METHODS:
        for seed in SEEDS:
            run = grouped[method, seed]
            if set(run) != set(names):
                raise ValueError(f"Incomplete run {method} {seed}")
            current_support = [(run[n]["targets"], run[n]["gt_pixels"], run[n]["image_pixels"]) for n in names]
            if support and current_support != support:
                raise ValueError(f"Unpaired references for {method} {seed}")
            support = current_support
            distributions[method, seed] = pooled_rates([run[n] for n in names], weights)
    for group in ["all", *sorted(set(walls))]:
        mask = np.asarray([group == "all" or wall == group for wall in walls], dtype=np.int64)
        for method in METHODS:
            seed_metrics = {}
            for seed in SEEDS:
                run = grouped[method, seed]
                point = pooled_rates([run[n] for n in names], mask[None, :])
                seed_metrics[seed] = {key:float(point[key][0]) for key in ENDPOINTS}
            family_rows.append(dict(group=group, method=method, tiles=int(sum(mask)),
                                    instances=int(mask @ [t[0] for t in support]), by_seed=seed_metrics,
                                    fixed_seed_mean={k:float(np.mean([m[k] for m in seed_metrics.values()]))
                                                     for k in ENDPOINTS}))
    summary = dict(wall_counts=Counter(walls), performance=family_rows)
    if not intervals:
        return summary
    primary = distributions[selection["primary_method"], selection["primary_seed"]]["recall70"]
    estimates = {}
    series = {"primary_recall70_percent": primary * 100}
    for key in ENDPOINTS:
        series[f"sam_proposals_minus_segformer_{key}_pp"] = 100 * np.mean([
            distributions["sam-proposals",seed][key] - distributions["independent",seed][key]
            for seed in SEEDS], axis=0)
    for key, values in series.items():
        draws = values[1:][np.isfinite(values[1:])]
        estimates[key] = dict(estimate=float(values[0]), ci95=np.percentile(draws, [2.5, 97.5]).tolist(),
                              defined_replicates=len(draws))
    return dict(**summary, conditional_intervals=estimates)


def main():
    selection_path = RESULTS / "selection.json"
    selection = json.loads(selection_path.read_bytes())
    new_path, old_path = RESULTS / "per_tile.csv", OUT / "per_tile.csv"
    new_manifest = EXTERNAL_MANIFEST.parent.with_name("141122-0144_fixed_03") / "tiles.csv"
    old_rows = [row for row in read_csv(old_path) if row["cohort"] == "141122-0144"]
    batches = dict(first_8=analyze(old_rows, EXTERNAL_MANIFEST, selection, intervals=False),
                   prospective_16=analyze(read_csv(new_path), new_manifest, selection, intervals=True))
    for row in read_csv(RESULTS / "scored.csv"):
        family = next(r for r in batches["prospective_16"]["performance"]
                      if (r["method"],r["group"]) == (row["method"],row["group"]))
        for key in ENDPOINTS:
            if not np.isclose(float(row[key]), family["by_seed"][int(row["seed"])][key], rtol=0, atol=1e-12):
                raise ValueError(f"Unreconciled {key} on {row['group']}")
    paths = [selection_path, old_path, new_path, EXTERNAL_MANIFEST, new_manifest, RESULTS / "scored.csv"]
    report = dict(primary_method=selection["primary_method"], primary_seed=selection["primary_seed"],
        protocol="Compare the two cohorts descriptively. For the new 16, resample tiles within source wall, "
                 "keeping the original count per wall. "
                 "Use identical draws for all settings. Pool counts prior to computing each rate. "
                 "For family differences, average paired differences over the same three fixed training seeds. "
                 "Unadjusted percentile intervals condition on these two walls and frozen models.",
        metric_units="Fractions in performance. Primary CI in percent; method differences in percentage points.",
        bootstrap_repeats=REPEATS, bootstrap_seed=BOOT_SEED,
        input_sha256={p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}, cohorts=batches)
    output = RESULTS / "building_b_comparison.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    print(output)


if __name__ == "__main__":
    main()
