"""Compare the DeepLabV3 baseline to archived zero-click runs on identical mural tiles."""

import csv
import json
from pathlib import Path
from statistics import mean, stdev

import cv2
import numpy as np
import torch

from mural_auto_segmenter import MuralAutoSegmenter, WINDOW, STRIDE
from training.evaluate_auto_workflow import evaluate_tile, read_cohort, write_csv
from training.evaluate_external_repeat import PACKET, RESULTS
from training.evaluate_mural import file_digest
from training.evaluate_mural_multiseed import OUT, METHODS, SEEDS, summarize_tiles
from training.finetune_mural import write_json
from training.mural_deeplab import ARCHITECTURE, BinaryDeepLabV3
from training.paired_mural_multiseed import BOOT_SEED, bootstrap_weights, interval_row, pooled_rates, read_csv


OUTPUT = Path("train_logs/mural_classic_auto")
SPLIT = Path("train_logs/mural_decoder_v1/decoder/split.json")
COHORTS = {"east_val": None, "east_test": None, "fixed_02": Path("mural_dataset_west/fixed_02"),
           "building_b_fixed_03": PACKET}
MEASURES = ("pixel_iou", "precision50", "recall50", "recall70")


def read(path):
    return json.loads(path.read_bytes())


class DeepLabSegmenter(MuralAutoSegmenter):
    def __init__(self, checkpoint):
        self.checkpoint_path = checkpoint
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if (state["architecture"], state["window"], state["stride"]) != (ARCHITECTURE, WINDOW, STRIDE):
            raise ValueError(f"Unexpected architecture or tiling in {checkpoint}")
        self.threshold = float(state["threshold"])
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = BinaryDeepLabV3()
        self.model.load_state_dict(state["model_state_dict"], strict=True)
        self.model.to(self.device, memory_format=torch.channels_last).eval()


def archived(cohort, references, method, seed):
    if cohort == "building_b_fixed_03":
        scored = read(RESULTS / method / f"seed_{seed}" / "scored.json")
        if scored["reference_digests"] != references:
            raise ValueError("Building B images/annotations differ from the original comparison")
        with (RESULTS / "scored.csv").open(encoding="utf-8-sig", newline="") as stream:
            row, = (r for r in csv.DictReader(stream) if r["method"] == method and
                    int(r["seed"]) == seed and r["group"] == "all")
        return {k: float(row[k]) for k in MEASURES}
    data = read(OUT / method / f"seed_{seed}" / f"{cohort}.json")
    if data["metadata"]["images"] != references:
        raise ValueError(f"Reference mismatch: {cohort} {method} {seed}")
    return {k: data["metrics"][k] for k in MEASURES}


def paired_external():
    cohort = "building_b_fixed_03"
    manifest = read_csv(PACKET / "tiles.csv")
    images = sorted(r["filename"] for r in manifest)
    walls = {r["filename"]: r["source"] for r in manifest}
    weights = bootstrap_weights(np.random.default_rng(BOOT_SEED), [walls[k] for k in images])
    original = read_csv(RESULTS / "per_tile.csv")
    differences = {k: [] for k in ("pixel_iou", "recall70", "precision50")}
    for seed in SEEDS:
        old = {Path(r["image"]).name: r for r in original if r["method"] == "sam-proposals" and int(r["seed"]) == seed}
        path = OUTPUT / "deeplabv3_r18" / f"seed_{seed}" / f"{cohort}.json"
        new = {Path(t["image"]).name: dict(targets=t["instances"], image_pixels=t["pixels"], **t["auto"])
               for t in read(path)["tiles"]}
        if sorted(old) != images or sorted(new) != images:
            raise ValueError(f"Unpaired image identifiers for seed {seed}")
        for k in images:
            for key in ("targets", "gt_pixels", "image_pixels"):
                if int(old[k][key]) != new[k][key]:
                    raise ValueError(f"Reference mismatch on {k}")
            for counts in (old[k], new[k]):
                counts["false_positive_pixels"] = int(counts["pred_pixels"]) - int(counts["intersection"])
        a = pooled_rates([old[k] for k in images], weights)
        b = pooled_rates([new[k] for k in images], weights)
        for name in differences:
            differences[name].append(100 * (a[name] - b[name]))
    targets = sum(int(t["targets"]) for t in old.values())
    rows = [interval_row(cohort, "sam-proposals", "deeplabv3_r18", "mean_42_43_44", name,
                         np.mean(deltas, axis=0), len(images), targets) for name, deltas in differences.items()]
    write_csv(OUTPUT / "paired_building_b.csv", rows)


@torch.inference_mode()
def main():
    cv2.setNumThreads(2)
    inputs = {c: read_cohort("batch" if path else c, path) for c, path in COHORTS.items()}
    records, paired = [], []
    for seed in SEEDS:
        folder = OUTPUT / "deeplabv3_r18" / f"seed_{seed}"
        weights = folder / "weights.pth"
        config = read(folder / "metrics.json")
        if (file_digest(weights), file_digest(SPLIT), seed) != (
                config["checkpoint_sha256"], config["split_sha256"], config["seed"]):
            raise ValueError(f"Unexpected checkpoint or split at {folder}")
        model = DeepLabSegmenter(weights)
        if model.threshold != config["validation"]["threshold"]:
            raise ValueError("Validation-selected threshold differs on reload")
        expected = {Path(r["image"]).as_posix(): r for r in config["validation"]["tiles"]}
        for cohort, (tiles, references, manifest) in inputs.items():
            tile_rows, case_rows = [], []
            for path, entries in tiles.items():
                tile, cases = evaluate_tile(path, entries, model, None)
                if cohort == "east_val":
                    val = expected[path.as_posix()]
                    if (tile["auto"]["pred_pixels"], tile["auto"]["intersection"]) != (
                            val["predicted_area"], val["intersection"]):
                        raise ValueError(f"Validation replay differs on {path}")
                tile_rows.append(tile)
                case_rows.extend(dict(image=tile["image"], **r) for r in cases)
            summary = summarize_tiles(tile_rows)
            write_json(folder / f"{cohort}.json", dict(summary=summary, tiles=tile_rows, instances=case_rows,
                       references=references, manifest_sha256=file_digest(manifest),
                       checkpoint_sha256=config["checkpoint_sha256"], threshold=model.threshold))
            for method in (*METHODS, "deeplabv3_r18"):
                metrics = summary if method == "deeplabv3_r18" else archived(cohort, references, method, seed)
                records.append(dict(cohort=cohort, method=method, seed=seed, tiles=summary["tiles"],
                                    instances=summary["instances"], **{k: metrics[k] for k in MEASURES}))
            print(f"{cohort} seed {seed}: DeepLabV3 IoU {summary['pixel_iou']:.2%}", flush=True)
    for cohort in COHORTS:
        for method in (*METHODS, "deeplabv3_r18"):
            rows = [r for r in records if r["cohort"] == cohort and r["method"] == method]
            pooled = {f"{k}_{statname}": fn(r[k] for r in rows) for k in MEASURES
                      for statname, fn in (("mean", mean), ("sd", stdev))}
            paired.append(dict(cohort=cohort, method=method, seeds=len(rows), tiles=rows[0]["tiles"],
                               instances=rows[0]["instances"], **pooled))
    write_csv(OUTPUT / "per_seed.csv", records)
    write_csv(OUTPUT / "comparison.csv", paired)
    paired_external()


if __name__ == "__main__":
    main()
