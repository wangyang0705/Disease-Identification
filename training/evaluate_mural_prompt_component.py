"""Evaluate restricting each zero-click SAM proposal to its prompted component on building A."""

import json
from copy import copy
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from mural_auto_proposals import SAMProposalSegmenter
from training.evaluate_auto_workflow import SAM_WEIGHTS, evaluate_tile, read_cohort, write_csv
from training.evaluate_mural import file_digest
from training.evaluate_mural_multiseed import checkpoint_path, simplify_instances, summarize_tiles
from training.finetune_mural import write_json


OUTPUT = Path("train_logs/mural_error_analysis/refinement")
ARCHIVE = Path("train_logs/mural_multiseed_v1/evaluation/sam-proposals/seed_42")
RULE = {
    "setting": "Existing seed-42 U-Net + fixed deployed SAM, single automatic positive point and box.",
    "comparison": "For each SAM proposal containing its existing point, retain only the 8-connected "
                  "foreground component containing that point before union. If SAM misses the point, "
                  "use the original U-Net fallback as before. No tuning of thresholds or weights.",
    "val_gate": "Evaluate on the 28 east validation tiles. Continue to east holdout if both true-positive "
                "counts (IoU .50 and .70) retain at least 95% of baseline, while FP count at .50 "
                "decreases and precision at .50 increases. Report pooled pixel IoU and FP area separately.",
    "scope": "Exploratory comparison. East holdout is the established 47-tile set used in earlier experiments."
}


class PromptComponentPredictor:
    """Apply the experimental mask rule without changing prompts, model execution or fallback."""

    def __init__(self, predictor):
        self.predictor = predictor

    def set_image(self, image):
        return self.predictor.set_image(image)

    def predict(self, *, point_coords, point_labels, box, multimask_output):
        if point_coords.shape != (1, 2) or point_labels.tolist() != [1] or multimask_output:
            raise ValueError("Expected one automatic positive prompt and a single returned mask")
        masks, scores, logits = self.predictor.predict(
            point_coords=point_coords, point_labels=point_labels, box=box, multimask_output=False)
        x, y = map(int, point_coords[0])
        if masks[0, y, x]:
            # Mark just the seed's 8-connected foreground. The base segmenter still
            # evaluates its original point-miss branch for an untouched missed mask.
            marked = masks[0].astype(np.uint8)
            cv2.floodFill(marked, None, (x, y), 2, flags=8)
            masks = (marked == 2)[None]
        return masks, scores, logits


class PromptComponentSegmenter(SAMProposalSegmenter):
    """Research variant using the production U-Net, SAM, prompting, fallback and tiling."""

    def __init__(self, baseline=None):
        baseline = baseline if baseline is not None else SAMProposalSegmenter()
        if not baseline.sam.is_loaded and not baseline.sam.load_model():
            raise RuntimeError("Unable to load deployed SAM")
        self.unet = baseline.unet
        self.sam = copy(baseline.sam)
        self.sam.predictor = PromptComponentPredictor(baseline.sam.predictor)


def compare(name, baseline, filtered):
    inputs, images, manifest = read_cohort(name, None)
    archive_path = ARCHIVE / f"{name}.json"
    old = json.loads(archive_path.read_bytes())
    metadata = old["metadata"]
    if (metadata["images"] != images or metadata["manifest_sha256"] != file_digest(manifest)
            or metadata["checkpoint_sha256"] != file_digest(baseline.unet.checkpoint_path)
            or metadata["implementation"][str(SAM_WEIGHTS)] != file_digest(Path(baseline.sam.loaded_weights_path))):
        raise ValueError("Input or weight identity differs from seed-42 archive")
    if len(inputs) != len(old["tiles"]):
        raise ValueError("Different number of archived tiles")
    rows, summaries, timings = [], {}, {}
    for stage, model in (("baseline", baseline), ("prompt_component", filtered)):
        start = perf_counter()
        tiles, instances = [], []
        for index, (image, entries) in enumerate(inputs.items()):
            tile, cases = evaluate_tile(image, entries, model, None)
            if stage == "baseline" and tile != old["tiles"][index]:
                raise ValueError(f"Seed-42 baseline tile parity failed: {image}")
            tiles.append(tile)
            instances.extend(dict(image=image.as_posix(), **case) for case in cases)
            s = tile["auto"]
            rows.append(dict(stage=stage, image=tile["image"], targets=tile["instances"], **s))
        if stage == "baseline" and simplify_instances(instances) != old["instances"]:
            raise ValueError(f"Seed-42 per-target parity failed for {name}")
        stats = summarize_tiles(tiles)
        if stage == "baseline" and stats != old["metrics"]:
            raise ValueError(f"Seed-42 archive totals differ for {name}")
        stats["fp50"] = stats["candidates"] - stats["tp50"]
        stats["fp_pixels"] = stats["pred_pixels"] - stats["intersection"]
        stats["per_class"] = {}
        for label in sorted({row["label"] for row in instances}):
            group = [row for row in instances if row["label"] == label]
            stats["per_class"][label] = dict(targets=len(group), **{
                f"tp{t}": sum(row[f"auto_{t}"] is not None for row in group) for t in (50, 70)})
        summaries[stage] = stats
        timings[stage] = round(perf_counter() - start, 2)
        print(name, stage, "predictions", stats["candidates"], "TP .50/.70", stats["tp50"], stats["tp70"],
              "seconds", timings[stage], flush=True)
    write_csv(OUTPUT / f"{name}_per_tile.csv", rows)
    old_stats, new_stats = summaries["baseline"], summaries["prompt_component"]
    gate = (all(new_stats[f"tp{t}"] >= .95 * old_stats[f"tp{t}"] for t in (50, 70))
            and new_stats["fp50"] < old_stats["fp50"] and new_stats["precision50"] > old_stats["precision50"])
    report = dict(cohort=name, **summaries, archive=str(archive_path), archive_sha256=file_digest(archive_path),
                  matched_baseline_to_archive_on_all_tiles=True, runtime_seconds_including_scoring=timings)
    if name == "east_val":
        report["passed_validation_gate"] = gate
    write_json(OUTPUT / f"{name}.json", report)
    return gate


@torch.inference_mode()
def main():
    cv2.setNumThreads(2)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "protocol.json", dict(**RULE, sha256={
        str(p): file_digest(Path(p)) for p in (Path(__file__), Path("mural_auto_proposals.py"),
            Path("training/evaluate_auto_workflow.py"), checkpoint_path("sam-proposals", 42), SAM_WEIGHTS)}))
    baseline = SAMProposalSegmenter()
    filtered = PromptComponentSegmenter(baseline)
    if compare("east_val", baseline, filtered):
        compare("east_test", baseline, filtered)
    else:
        print("East validation gate not passed; comparison on east holdout was not run.", flush=True)


if __name__ == "__main__":
    main()
