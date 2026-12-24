"""One fixed, east-only experiment mining confident U-Net false positives for training crops."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from mural_auto_proposals import SAMProposalSegmenter
from mural_auto_segmenter import DEFAULT_CHECKPOINT, WINDOW, MuralAutoSegmenter, probability_regions
from training import train_mural_auto as trainer
from training.evaluate_auto_workflow import SAM_WEIGHTS, evaluate_tile, read_cohort, write_csv
from training.evaluate_mural_multiseed import OUT as ARCHIVE, simplify_instances, summarize_tiles
from training.finetune_mural import write_json


OUTPUT = Path("train_logs/mural_error_analysis/frontend")
SPLIT = Path("train_logs/mural_decoder_v1/decoder/split.json")
MARGIN = 16
CONFIDENCE = .70
HARD_PER_BATCH = 2
SAMPLING = ("Sample 2/8 crops from uniformly chosen eligible east-training tiles, then uniformly among "
            "their native pixels at U-Net p>=0.70 and Euclidean distance >16 px from reference foreground. "
            "Use independent 128..383 px x/y offsets clipped to tile bounds. Keep the entire original "
            "crop reference. Remaining 6/8 follow original half uniform, half polygon-centred sampling.")
GATE = ("On east validation require at least 10% reduction in false-positive pixel area and at least "
        "95% retention of each of the baseline one-to-one matched counts at IoU .50 and .70. "
        "Apply the same gate for the downstream proposal pipeline before checking east holdout.")


def read(path):
    return json.loads(path.read_bytes())


class HardNegativeSampler:
    def __init__(self, eligible, names):
        self.eligible = eligible
        self.names = names
        self.indices = list(eligible)
        self.draws = {names[i]: 0 for i in self.indices}

    def __call__(self, tiles, rng, slot):
        if slot >= HARD_PER_BATCH:
            return None
        i = self.indices[rng.integers(len(self.indices))]
        name, _, target, _ = tiles[i]
        if name != self.names[i]:
            raise ValueError("Training order differs from the mining manifest")
        pool = self.eligible[i]
        y, x = np.unravel_index(pool[rng.integers(len(pool))], target.shape)
        if target[y, x]:
            raise ValueError("Mined false positive overlaps the training reference foreground")
        h, w = target.shape
        left = int(np.clip(x - rng.integers(WINDOW//4, 3*WINDOW//4), 0, w-WINDOW))
        top = int(np.clip(y - rng.integers(WINDOW//4, 3*WINDOW//4), 0, h-WINDOW))
        self.draws[name] += 1
        return i, left, top


@torch.inference_mode()
def mine():
    baseline = MuralAutoSegmenter()
    old = read(DEFAULT_CHECKPOINT.with_name("metrics.json"))
    if trainer.digest(DEFAULT_CHECKPOINT) != old["checkpoint_sha256"] or old["split_sha256"] != trainer.digest(SPLIT):
        raise ValueError("Baseline checkpoint or spatial split differs from seed 42")
    if baseline.threshold != float(np.float32(CONFIDENCE)):
        raise ValueError("Miner threshold differs from the deployed U-Net")
    rows = read(SPLIT)
    train, counts = trainer.load_tiles(rows, "train")
    if len(train) != old["train_tiles"] or counts != old["train_polygon_counts"]:
        raise ValueError("Mining population differs from original training split")
    manifest = {r["image"]: Path(r["annotation"]) for r in rows if r["split"] == "train"}
    names, eligible, details = [], {}, []
    for i, (name, rgb, target, _) in enumerate(train):
        probability = np.empty(target.shape, np.float32)
        for region, values in probability_regions(baseline.model, rgb, baseline.device):
            probability[region] = values
        distance = cv2.distanceTransform(1-target, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        indices = np.flatnonzero((probability >= np.float32(CONFIDENCE)) & (distance > MARGIN)).astype(np.int32)
        names.append(name)
        if indices.size:
            eligible[i] = indices
        details.append(dict(image=name, image_sha256=trainer.digest(Path(name)), ref_sha256=trainer.digest(manifest[name]),
                            eligible_pixels=int(indices.size), flat_indices_sha256=hashlib.sha256(indices.tobytes()).hexdigest()))
    if not eligible:
        raise ValueError("No eligible training pixels at the fixed threshold")
    write_json(OUTPUT/"mining.json", dict(train_tiles=len(train), eligible_tiles=len(eligible),
               eligible_pixels=sum(len(v) for v in eligible.values()), tiles=details))
    print("Mining complete:", len(eligible), "eligible tiles", sum(len(v) for v in eligible.values()), "pixels", flush=True)
    return HardNegativeSampler(eligible, names)


def gate(before, after):
    return (after["fp_pixels"] <= .90 * before["fp_pixels"]
            and all(after[f"tp{t}"] >= .95*before[f"tp{t}"] for t in (50, 70)))


@torch.inference_mode()
def compare(cohort, method, model):
    inputs, files, source = read_cohort(cohort, None)
    reference = ARCHIVE / method / "seed_42" / f"{cohort}.json"
    archive = read(reference)
    if files != archive["metadata"]["images"] or trainer.digest(source) != archive["metadata"]["manifest_sha256"]:
        raise ValueError("Different evaluation tiles or annotations")
    seed42 = archive["metrics"].copy()
    seed42["fp_pixels"] = seed42["pred_pixels"] - seed42["intersection"]
    checkpoint = OUTPUT/"weights.pth"
    metrics = read(OUTPUT/"metrics.json")
    sha = trainer.digest(checkpoint)
    if sha != metrics["checkpoint_sha256"]:
        raise ValueError("Unexpected trial checkpoint")
    per_class = {}
    tiles, records, paired = [], [], []
    selected_areas = {tile["image"]:tile for tile in metrics["validation"]["tiles"]}
    for index, (path, entries) in enumerate(inputs.items()):
        tile, cases = evaluate_tile(path, entries, model, None)
        before = archive["tiles"][index]
        if before["image"] != tile["image"] or before["instances"] != tile["instances"]:
            raise ValueError("Unpaired evaluation case")
        for setting, t in (("original", before), ("hard_negatives", tile)):
            paired.append(dict(image=t["image"], setting=setting, targets=t["instances"], **t["auto"]))
        if (method, cohort) == ("unet", "east_val"):
            check = selected_areas[path.as_posix()]
            if (tile["auto"]["pred_pixels"], tile["auto"]["intersection"]) != (check["predicted_area"], check["intersection"]):
                raise ValueError(f"Replayed validation differs for {path}")
        tiles.append(tile)
        records.extend(dict(image=path.as_posix(), **row) for row in cases)
    records = simplify_instances(records)
    for setting, data in (("original", archive["instances"]), ("hard_negatives", records)):
        per_class[setting] = {}
        for label in sorted({r["label"] for r in data}):
            subset = [r for r in data if r["label"] == label]
            per_class[setting][label] = dict(targets=len(subset), **{
                f"tp{t}":sum(r[f"auto_{t}"] is not None for r in subset) for t in (50,70)})
    trial = summarize_tiles(tiles)
    trial["fp_pixels"] = trial["pred_pixels"] - trial["intersection"]
    passed = gate(seed42, trial)
    summary = dict(cohort=cohort, method=method, original=seed42, hard_negatives=trial, per_class=per_class,
                   trial_sha256=sha, baseline_record_sha256=trainer.digest(reference))
    if cohort == "east_val":
        summary["passed_gate"] = passed
    write_json(OUTPUT / f"{method}_{cohort}.json", summary)
    write_csv(OUTPUT / f"{method}_{cohort}_per_tile.csv", paired)
    print(cohort, method, "FP pixels", seed42["fp_pixels"], trial["fp_pixels"], "TP .50/.70",
          seed42["tp50"], trial["tp50"], seed42["tp70"], trial["tp70"], "gate", passed, flush=True)
    return passed


def train():
    if (OUTPUT / "weights.pth").exists():
        raise FileExistsError("Existing trial weights; use --evaluate for the frozen checkpoint")
    write_json(OUTPUT/"protocol.json", dict(seed=42, hard_per_batch=HARD_PER_BATCH, sampling=SAMPLING,
               epochs=16, steps=24, batch=8, gate=GATE, source_scope="Building A east wall only",
               initialization="Fresh ImageNet ResNet18 encoder and randomly initialized U-Net decoder",
               sha256={str(p): trainer.digest(Path(p)) for p in
                       (Path(__file__), Path(trainer.__file__), DEFAULT_CHECKPOINT, SAM_WEIGHTS, SPLIT)}))
    sampler = mine()
    trainer.main(["--out",str(OUTPUT), "--seed","42", "--epochs","16","--steps","24","--batch","8"],
                 crop_sampler=sampler, sampling_description=SAMPLING)
    if sum(sampler.draws.values()) != HARD_PER_BATCH*24*16:
        raise ValueError("Unexpected number of hard-negative samples")
    write_json(OUTPUT/"sampled.json", dict(total_training_crops=16*24*8,
               hard_negative_crops=sum(sampler.draws.values()), per_tile=sampler.draws))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true", help="Only reload and score the existing trial")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not args.evaluate:
        train()
    model = MuralAutoSegmenter(OUTPUT / "weights.pth")
    if compare("east_val", "unet", model):
        pipeline = SAMProposalSegmenter()
        pipeline.unet = model
        if compare("east_val", "sam-proposals", pipeline):
            compare("east_test", "unet", model)
            compare("east_test", "sam-proposals", pipeline)


if __name__ == "__main__":
    main()
