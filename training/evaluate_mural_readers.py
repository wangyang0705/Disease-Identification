"""Compare two independent polygon readings from the west-wall blind review packet."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops

from training.evaluate_auto_workflow import Region, iou_matrix, match, ratio
from training.evaluate_mural import file_digest
from training.evaluate_west_pilot import ARCHIVED_CONTROLS, CLASSES, PILOT, load_tiles
from training.finetune_mural import write_json


def manifests(folder):
    with (folder / "tiles.csv").open(encoding="utf-8-sig", newline="") as handle:
        return {row["filename"]: tuple(row[k] for k in ("source", "x0", "y0", "x1_exclusive", "y1_exclusive"))
                for row in csv.DictReader(handle)}


def regions(samples, label):
    result = []
    for ids, s in samples:
        if label is None or label == s.name:
            result.append((ids, Region(s.x, s.y, s.mask.astype(bool), int(s.mask.sum()))))
    return result


def compare_masks(first, second, size, label):
    left, right = regions(first, label), regions(second, label)
    canvases = []
    for group in (left, right):
        canvas = np.zeros(size, dtype=bool)
        for _, item in group:
            item.paste(canvas)
        canvases.append(canvas)
    a, b = (int(np.count_nonzero(c)) for c in canvases)
    common = int(np.count_nonzero(canvases[0] & canvases[1]))
    ious = iou_matrix([r for _, r in left], [r for _, r in right])
    pairs = match(ious, .5)
    return dict(reader_a_area=a, reader_b_area=b, intersection=common,
                iou=ratio(common, a+b-common), dice=ratio(2*common, a+b),
                reader_a_instances=len(left), reader_b_instances=len(right),
                pairs=[dict(a_shape_indices=left[i][0], b_shape_indices=right[j][0], iou=float(ious[i, j]))
                       for i, j in pairs.items()])


def summarize(rows):
    positive = [r for r in rows if r["iou"] is not None]
    summary = dict(tiles=len(rows), union_positive_tiles=len(positive), both_empty=len(rows)-len(positive),
                   only_a_positive=sum(r["reader_a_area"]>0 and r["reader_b_area"]==0 for r in rows),
                   only_b_positive=sum(r["reader_b_area"]>0 and r["reader_a_area"]==0 for r in rows))
    areas = [sum(r[k] for r in rows) for k in ("reader_a_area", "reader_b_area", "intersection")]
    a, b, overlap = areas
    ia, ib = (sum(r[k] for r in rows) for k in ("reader_a_instances", "reader_b_instances"))
    pairs = [p for r in rows for p in r["pairs"]]
    summary.update(mean_tile_dice=np.mean([r["dice"] for r in positive]).item() if positive else None,
                   mean_tile_iou=np.mean([r["iou"] for r in positive]).item() if positive else None,
                   pooled_dice=ratio(2*overlap, a+b), pooled_iou=ratio(overlap, a+b-overlap),
                   reader_a_instances=ia, reader_b_instances=ib, matches=len(pairs),
                   unmatched_a=ia-len(pairs), unmatched_b=ib-len(pairs),
                   matched_mean_iou=np.mean([p["iou"] for p in pairs]).item() if pairs else None,
                   symmetric_instance_f1=ratio(2*len(pairs), ia+ib))
    return summary


def evaluate(packet, key_path):
    second, second_hashes = load_tiles(packet)
    key = json.loads(key_path.read_bytes())
    if set(key) != {p.name for p in second}:
        raise ValueError("Incomplete mapping for the blind packet")
    targets = [Path(p).resolve() for p in key.values()]
    if len(set(targets)) != len(targets):
        raise ValueError("Duplicate first-reader image in blind packet")
    originals = {}
    for batch, archived in ((PILOT, False), (ARCHIVED_CONTROLS, True)):
        tiles, hashes = load_tiles(batch, archived_controls=archived)
        coordinates = manifests(batch)
        for p, shapes in tiles.items():
            originals[p.resolve()] = (shapes, coordinates[p.name], hashes[p.name])
    coords = manifests(packet)
    collected = defaultdict(list)
    cases = []
    different_labels = []
    for image, shapes_b in second.items():
        p = Path(key[image.name]).resolve()
        if p not in originals:
            raise ValueError(f"Unknown first-reader image for {image.name}")
        shapes_a, original_coords, sha = originals[p]
        if original_coords != coords[image.name]:
            raise ValueError(f"Mismatched source wall or coordinates for {image.name}")
        with Image.open(image) as blind, Image.open(p) as original:
            if blind.size != original.size or ImageChops.difference(blind.convert("RGB"), original.convert("RGB")).getbbox():
                raise ValueError(f"Reader images have different pixels: {image.name}")
            size = (blind.height, blind.width)
        comparisons = {}
        for label in [*sorted(CLASSES), None]:
            category = label or "all_damage_class_agnostic"
            item = compare_masks(shapes_a, shapes_b, size, label)
            comparisons[category] = item
            collected[category].append(item)
        first_labels = {tuple(ids): sample.name for ids, sample in shapes_a}
        second_labels = {tuple(ids): sample.name for ids, sample in shapes_b}
        for pair in comparisons["all_damage_class_agnostic"]["pairs"]:
            first_label = first_labels[tuple(pair["a_shape_indices"])]
            second_label = second_labels[tuple(pair["b_shape_indices"])]
            if first_label != second_label:
                different_labels.append(dict(blind_image=image.name, **pair,
                                             a_label=first_label, b_label=second_label))
        cases.append(dict(blind_image=image.name, first_image=key[image.name], first_hashes=sha,
                          second_hashes=second_hashes[image.name], comparisons=comparisons))
    aggregate = {category: summarize(entries) for category, entries in collected.items()}
    total = aggregate["all_damage_class_agnostic"]
    same_label_pairs = sum(aggregate[label]["matches"] for label in CLASSES)
    return dict(manifest_sha256=file_digest(packet/"tiles.csv"), key_sha256=file_digest(key_path),
                method="Common image coordinates. Tile metrics include either-reader-positive tiles. "
                       "Single-empty agreement is zero. Double-empty cases are counted and excluded from "
                       "means. Instance matching maximizes the number of one-to-one IoU >= 0.50 matches, "
                       "then their summed IoU. Class-specific entries require the same label.",
                aggregate=aggregate,
                class_aware_micro=dict(matches=same_label_pairs, symmetric_instance_f1=ratio(
                    2*same_label_pairs, total["reader_a_instances"] + total["reader_b_instances"])),
                differently_labeled_spatial_pairs=different_labels, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, default=Path("mural_dataset_west/second_reader"))
    parser.add_argument("--key", type=Path, default=Path("train_logs/west_pilot_01/second_reader_key.json"))
    parser.add_argument("--out", type=Path, default=Path("train_logs/west_pilot_01/second_reader_agreement.json"))
    args = parser.parse_args()
    report = evaluate(args.packet, args.key)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, report)
    print(args.out, report["aggregate"]["all_damage_class_agnostic"])


if __name__ == "__main__":
    main()
