"""Aggregate saved tile and instance evaluations by original wall image in the batch manifest."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from training.evaluate_auto_workflow import STAGES, summarize, write_csv
from training.evaluate_mural import file_digest
from training.finetune_mural import write_json


def stage_results(tiles, instances, stages):
    result = {stage: summarize(tiles, instances, stage) for stage in stages}
    if "corrected" in stages:
        result["corrections"] = {key: sum(t["corrections"][key] for t in tiles) for key in tiles[0]["corrections"]}
    return result


def by_wall(results_dir, manifest=None):
    summary_path = results_dir / "summary.json"
    tiles_path = results_dir / "tiles.json"
    instances_path = results_dir / "instances.json"
    summary = json.loads(summary_path.read_bytes())
    manifest = manifest or Path(summary["manifest"])
    if manifest.suffix.lower() != ".csv" or file_digest(manifest) != summary["manifest_sha256"]:
        raise ValueError("Expected the tiles.csv used in this batch evaluation")
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    sources = {r["filename"]: r["source"].strip() for r in rows}
    if len(sources) != len(rows) or not all(sources.values()):
        raise ValueError("Expected a unique tile filename and nonempty source wall for every manifest row")
    tiles = json.loads(tiles_path.read_bytes())
    instances = json.loads(instances_path.read_bytes())
    tile_names = [Path(t["image"]).name for t in tiles]
    if not tiles or len(set(tile_names)) != len(tiles) or set(tile_names) != set(sources):
        raise ValueError("Evaluated tiles and manifest filenames differ")
    targets = defaultdict(dict)
    for item in instances:
        by_id = targets[item["image"]]
        if item["target"] in by_id:
            raise ValueError(f"Duplicate instance in {item['image']}")
        by_id[item["target"]] = item
    tiles_by_wall = defaultdict(list)
    instances_by_wall = defaultdict(list)
    for t in tiles:
        source = sources[Path(t["image"]).name]
        records = targets.pop(t["image"], {})
        if set(records) != set(range(1, t["instances"] + 1)):
            raise ValueError(f"Instance count or numbering differs for {t['image']}")
        tiles_by_wall[source].append(t)
        instances_by_wall[source].extend(records.values())
    if targets:
        raise ValueError("Found instance records belonging to unknown tiles")
    stages = [stage for stage in STAGES if stage in summary["results"]]
    if stage_results(tiles, instances, stages) != summary["results"]:
        raise ValueError("Saved per-tile and per-instance results do not reproduce the batch summary")
    walls = {}
    for source, group in tiles_by_wall.items():
        walls[source] = dict(images=[Path(t["image"]).name for t in group],
                             reviewed_negative_tiles=sum(t["instances"] == 0 for t in group),
                             results=stage_results(group, instances_by_wall[source], stages))
    return dict(cohort=summary["cohort"], variant=summary["variant"], wall_count=len(walls), walls=walls,
                grouping="Each distinct source photograph in tiles.csv is one wall group. "
                         "Recall intervals resample tiles only within that source.",
                input_sha256={str(path):file_digest(path) for path in (manifest, summary_path, tiles_path, instances_path)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Completed evaluate_auto_workflow cohort directory")
    parser.add_argument("--manifest", type=Path, help="Optional relocated copy of the original batch tiles.csv")
    args = parser.parse_args()
    report = by_wall(args.results, args.manifest)
    rows = []
    for source, wall in report["walls"].items():
        for stage in STAGES:
            if stage in wall["results"]:
                s = wall["results"][stage]
                for threshold in s["thresholds"]:
                    rows.append(dict(source=source, stage=stage, tiles=s["tiles"], instances=s["instances"],
                                     micro_pixel_iou=s["micro_pixel_iou"], micro_pixel_dice=s["micro_pixel_dice"],
                                     reviewed_negative_tiles=wall["reviewed_negative_tiles"], **threshold))
    write_json(args.results/"by_wall.json", report)
    write_csv(args.results/"by_wall.csv", rows)
    print(f"{report['wall_count']} source wall(s) in {args.results}", flush=True)


if __name__ == "__main__":
    main()
