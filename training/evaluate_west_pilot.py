"""Evaluate frozen models on west-wall instance prompts and reviewed healthy tiles."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from training.evaluate_mural import file_digest, load_segmenter, summarize
from training.finetune_mural import Instance, write_json


PILOT = Path("mural_dataset_west/pilot_01")
CLASSES = {"water_stain", "paint_peeling", "plaster_peeling", "mud_stain", "crack"}
ARCHIVED_CONTROLS = PILOT / "reviewed_no_damage/initial_01_to_04"


def load_tiles(batch=PILOT, *, archived_controls=False, selected_names=None):
    with (batch / "tiles.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    folder = batch if archived_controls else batch / "Images"
    names = [row["filename"] for row in rows]
    if not names or len(set(names)) != len(names) or any(Path(n).name != n for n in names):
        raise ValueError(f"Invalid or duplicate tile names in {batch / 'tiles.csv'}")
    expected = set(names)
    if expected != {image.name for image in folder.glob("*.png")}:
        raise ValueError(f"PNG files do not match {batch / 'tiles.csv'}")
    if selected_names is not None:
        selected_names = set(selected_names)
        if not selected_names or not selected_names <= expected:
            raise ValueError(f"Unknown or empty reference subset in {batch}")
        rows = [r for r in rows if r['filename'] in selected_names]
        names = [r['filename'] for r in rows]
    expected_json = {Path(name).with_suffix(".json").name for name in names}
    actual_json = {ann.name for ann in folder.glob("*.json")}
    if selected_names is not None:
        actual_json &= expected_json
    if not archived_controls and expected_json != actual_json:
        raise ValueError(f"Incomplete or mismatched batch: missing={sorted(expected_json-actual_json)}, "
                         f"unexpected={sorted(actual_json-expected_json)}")
    tiles = {}
    files = {}
    for row in rows:
        image = folder / row["filename"]
        ann = image.with_suffix(".json")
        rgb = cv2.imread(str(image))
        if rgb is None:
            raise ValueError(f"Could not decode {image}")
        height, width = rgb.shape[:2]
        if (width != int(row["x1_exclusive"]) - int(row["x0"])
                or height != int(row["y1_exclusive"]) - int(row["y0"])):
            raise ValueError(f"Crop coordinates and pixel dimensions differ for {image}")
        digest = file_digest(image)
        if row.get("sha256") and digest != row["sha256"]:
            raise ValueError(f"PNG checksum differs from tiles.csv for {image}")
        if archived_controls:
            if row.get("review_status") != "user_confirmed_no_damage" or digest != row.get("sha256"):
                raise ValueError(f"Unconfirmed or changed archived control: {image}")
            if ann.exists() and json.loads(ann.read_bytes()).get("shapes") != []:
                raise ValueError(f"Archived negative review conflicts with {ann}")
            tiles[image] = []
            files[image.name] = {"png": digest, "review": "user_confirmed_no_damage (tiles.csv)"}
            continue
        data = json.loads(ann.read_bytes())
        if image.name != data["imagePath"] or (height, width) != (data["imageHeight"], data["imageWidth"]):
            raise ValueError(f"Image metadata mismatch in {ann}")
        if not isinstance(data["shapes"], list):
            raise ValueError(f"Invalid shapes in {ann}")
        reviewed_negative = data.get("flags", {}).get("reviewed_no_damage", False)
        if not isinstance(reviewed_negative, bool) or reviewed_negative != (len(data["shapes"]) == 0):
            raise ValueError(f"Expected disease polygons or an empty reviewed_no_damage tile in {ann}")
        groups = defaultdict(list)
        for i, shape in enumerate(data["shapes"], 1):
            xy = np.asarray(shape["points"], dtype=float)
            # Labelme allows vertices on the outer image edges. Instance rasterizes
            # onto a pixel-bounded canvas, so OpenCV clips those edges to the image.
            if (shape["label"] not in CLASSES or shape["shape_type"] != "polygon"
                    or xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 3 or not np.isfinite(xy).all()
                    or np.any(xy < 0) or np.any(xy > [width, height])):
                raise ValueError(f"Invalid polygon {i} in {ann}")
            group = shape.get("group_id")
            key = (shape["label"], ("polygon", i) if group is None else ("group", group))
            groups[key].append((i, np.rint(xy).astype(np.int32)))
        tiles[image] = [([i for i, _ in entries], Instance(str(image), label, [xy for _, xy in entries], width, height))
                        for (label, _), entries in groups.items()]
        files[image.name] = {"png": digest, "json": file_digest(ann)}
    return tiles, files


@torch.no_grad()
def score(tiles, weights):
    segmenter = load_segmenter(weights)
    values = {stage: {n: defaultdict(list) for n in (1, 3)} for stage in ("raw", "gui")}
    rows = []
    controls = []
    for image, instances in tiles.items():
        rgb = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2RGB)
        segmenter.predictor.set_image(rgb)
        if not instances:
            height, width = rgb.shape[:2]
            points = [[width // 2, height // 2]]
            labels = [1]
            masks, _, _ = segmenter.predictor.predict(np.array(points), np.array(labels), multimask_output=False)
            raw = masks[0].astype(bool)
            gui = segmenter.postprocess_point_mask(raw, (height, width), points, labels)
            if not controls and not np.array_equal(gui, segmenter.segment_with_points(rgb, points, labels)):
                raise RuntimeError("GUI entry point returned a different mask for the negative control")
            item = dict(image=image.name, points=points, labels=labels)
            for stage, pred in (("raw", raw), ("gui", gui)):
                pixels = int(np.count_nonzero(pred))
                item[stage] = {"pixels": pixels, "area_fraction": pixels / (height * width)}
            controls.append(item)
        for shape_ids, instance in instances:
            for clicks in (1, 3):
                target, points, labels = instance.tensors(clicks, False)
                masks, _, _ = segmenter.predictor.predict(np.array(points), np.array(labels), multimask_output=False)
                raw = masks[0].astype(bool)
                gui = segmenter.postprocess_point_mask(raw, instance.size, points, labels)
                if not rows and not np.array_equal(gui, segmenter.segment_with_points(rgb, points, labels)):
                    raise RuntimeError("GUI entry point returned a different mask")
                item = dict(image=image.name, shape_indices=shape_ids, label=instance.name,
                            clicks=clicks, points=points, labels=labels)
                for stage, pred in (("raw", raw), ("gui", gui)):
                    iou = np.count_nonzero(pred & target) / np.count_nonzero(pred | target)
                    item[stage] = {"iou": iou, "pixels": int(pred.sum())}
                    values[stage][clicks][instance.name].append(iou)
                rows.append(item)
    result = {}
    for stage, v in values.items():
        if rows:
            result[stage] = summarize(v)
        else:
            result[stage] = {n: {"per_class": {}, "macro": None} for n in (1, 3)}
            result[stage]["selection_score"] = None
    result["instances"] = rows
    negative_summary = {}
    for stage in ("raw", "gui"):
        nonempty = sum(item[stage]["pixels"] > 0 for item in controls)
        negative_summary[stage] = dict(nonempty_tiles=nonempty,
                                       nonempty_rate=nonempty / len(controls) if controls else None,
                                       mean_area_fraction=float(np.mean([item[stage]["area_fraction"]
                                                                        for item in controls])) if controls else None)
    result["negative_controls"] = dict(tiles=len(controls), summary=negative_summary, predictions=controls)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--batch", type=Path, help="Batch containing tiles.csv and an Images folder")
    group.add_argument("--archived-controls", action="store_true", help="Score the four human-confirmed pilot controls")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    batch = ARCHIVED_CONTROLS if args.archived_controls else args.batch or PILOT
    tiles, files = load_tiles(batch, archived_controls=args.archived_controls)
    weights = Path("mural_dataset/trained_sam2_model_best.pth")
    base = Path("checkpoints/sam2.1_hiera_l.pt")
    provenance = json.loads(Path("train_logs/mural_decoder_v1/comparison.json").read_bytes())
    digest = file_digest(weights)
    if digest != provenance["deployment"]["sha256"]:
        raise ValueError("Deployed weights differ from the frozen east-wall checkpoint")
    counts = Counter(s.name for group in tiles.values() for _, s in group)
    coverage = Counter(label for instances in tiles.values() for label in {s.name for _, s in instances})
    report = dict(batch=batch.as_posix(), manifest_sha256=file_digest(batch / "tiles.csv"),
                  images=files, counts={label: counts[label] for label in sorted(CLASSES)},
                  tiles_per_class={label: coverage[label] for label in sorted(CLASSES)},
                  positive_tiles=sum(bool(group) for group in tiles.values()),
                  reviewed_negative_tiles=sum(not group for group in tiles.values()),
                  sha256={"official": file_digest(base), "finetuned": digest},
                  metric="mean instance IoU per class, then unweighted mean over observed disease classes",
                  negative_metric="Response to one erroneous positive point at the center of a reviewed healthy tile. "
                                  "Nonempty rate and mean mask area fraction are measured per tile, separately from "
                                  "instance IoU. Automatic detection accuracy is outside this protocol.",
                  sam2_segmenter_sha256=file_digest(Path("sam2_segmenter.py")),
                  torch_version=torch.__version__)
    report["point_postprocessing_sha256"] = file_digest(Path("mural_point_postprocessing.py"))
    for name, path in (("official", None), ("finetuned", weights)):
        report[name] = score(tiles, path)
        print(name, {n: report[name]["gui"][n]["macro"] for n in (1, 3)},
              "negative controls", report[name]["negative_controls"]["summary"]["gui"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, report)


if __name__ == "__main__":
    main()
