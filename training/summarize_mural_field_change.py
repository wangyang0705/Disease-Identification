"""Paired tile changes after an operator reviewed building B's eight-image packet."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from training.paired_mural_multiseed import BOOT_SEED, OUT, REPEATS, bootstrap_weights, pooled_rates, read_csv


def main():
    base = OUT.parent
    metrics_path = base / "operator_field_metrics.json"
    key_path = base / "operator_reference_key.json"
    manifest = Path("mural_dataset_external/141122-0144_fixed_03/tiles.csv")
    metrics = json.loads(metrics_path.read_bytes())
    key = json.loads(key_path.read_bytes())
    sources = {r["filename"]: r for r in read_csv(manifest)}
    tiles = sorted(metrics["tiles"], key=lambda t: t["image"])
    if metrics["status"] != "complete" or [t["image"] for t in tiles] != sorted(key):
        raise ValueError("Expected one complete review for each paired tile")
    walls, tile_changes = [], []
    for tile in tiles:
        reference = sources[key[tile["image"]]]
        if tile["sha256"]["reference"]["png"] != reference["sha256"]:
            raise ValueError(f"Reference mapping differs for {tile['image']}")
        walls.append(Path(reference["source"]).stem)
        auto, reviewed = tile["auto"], tile["reviewed"]
        difference = None
        if auto["union_iou"] is not None and reviewed["union_iou"] is not None:
            difference = (reviewed["union_iou"] - auto["union_iou"]) * 100
        tile_changes.append(dict(image=tile["image"], wall=walls[-1], targets=tile["instances"],
                                 pixel_iou_difference_pp=difference, strict_matches_auto=auto["tp70"],
                                 strict_matches_reviewed=reviewed["tp70"],
                                 strict_matches_difference=reviewed["tp70"] - auto["tp70"]))

    weights = bootstrap_weights(np.random.default_rng(BOOT_SEED), walls)
    distributions = {}
    for stage in ("auto", "reviewed"):
        rows = []
        for tile in tiles:
            row = dict(tile[stage], targets=tile["instances"], image_pixels=tile["pixels"])
            row["false_positive_pixels"] = row["pred_pixels"] - row["intersection"]
            rows.append(row)
        distributions[stage] = pooled_rates(rows, weights)

    paired = {}
    for name in ("pixel_iou", "recall70", "precision50"):
        differences = (distributions["reviewed"][name] - distributions["auto"][name]) * 100
        draws = differences[1:][np.isfinite(differences[1:])]
        paired[name] = dict(difference_pp=float(differences[0]) if np.isfinite(differences[0]) else None,
                            ci95_pp=np.percentile(draws, [2.5, 97.5]).tolist() if draws.size else None,
                            defined_bootstrap_draws=len(draws))

    direction_counts = {}
    for name in ("pixel_iou_difference_pp", "strict_matches_difference"):
        values = [r[name] for r in tile_changes if r[name] is not None]
        direction_counts[name] = dict(increased=sum(v > 0 for v in values), equal=values.count(0),
                                      decreased=sum(v < 0 for v in values), undefined=len(tiles) - len(values))
    report = dict(protocol="Reviewed minus automatic, paired on tiles. Percentile intervals from resampling "
                           "tiles with replacement separately within each wall, sharing draws across stages. "
                           "Each draw pools counts before division. Intervals condition on this operator, "
                           "the two walls, submitted packet and frozen weights.",
                  bootstrap_seed=BOOT_SEED, bootstrap_repeats=REPEATS, wall_counts=Counter(walls),
                  input_sha256={p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in (metrics_path, key_path, manifest)},
                  paired=paired, tile_direction_counts=direction_counts, tiles=tile_changes)
    path = base / "operator_field_paired.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    print(path)


if __name__ == "__main__":
    main()
