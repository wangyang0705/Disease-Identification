"""Compare oversampling current crack annotations or adding reviewed A training tiles to the original U-Net."""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from mural_auto_segmenter import WINDOW
from training import train_mural_auto as trainer
from training.evaluate_mural_multiseed import SEEDS, checkpoint_path
from training.finetune_mural import wall_split, write_json


OUT = Path("train_logs/mural_auto_data_experiment")
SPLIT = Path("train_logs/mural_decoder_v1/decoder/split.json")
SAMPLING = ("2 of 8 from stratified manual crack foreground pixels, 1 of 8 from high black-hat response "
            "in reference background >16px away from foreground, 5 of 8 original sampling. "
            "Uniform within eligible tiles and polygons; native labels for the full crop.")


def read(path):
    return json.loads(Path(path).read_bytes())


class TargetedSampler:
    def __init__(self, rows):
        train, _ = trainer.load_tiles(rows, "train")
        names = {r["image"]: r["annotation"] for r in rows if r["split"] == "train"}
        self.names = [t[0] for t in train]
        self.cracks, self.lines = {}, {}
        self.draws = Counter()
        self.geometry = []
        for i, (name, rgb, mask, _) in enumerate(train):
            ann_file = Path(names[name])
            patches = []
            for shape in read(ann_file)["shapes"]:
                if shape["label"] != "crack":
                    continue
                points = np.rint(shape["points"]).astype(np.int32)
                x, y, w, h = cv2.boundingRect(points)
                small = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(small, [points - [x, y]], 1)
                yy, xx = np.nonzero(small)
                absolute = np.ravel_multi_index((yy+y, xx+x), rgb.shape[:2])
                patches.append(absolute)
            if patches:
                self.cracks[i] = patches
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
            safe = cv2.distanceTransform(1-mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) > 16
            if safe.any():
                threshold = max(8., np.percentile(blackhat[safe], 95))
                available = np.flatnonzero(safe & (blackhat >= threshold)).astype(np.int32)
                if available.size:
                    self.lines[i] = available
            self.geometry.append(dict(image=name, image_sha256=trainer.digest(Path(name)),
                                      annotation_sha256=trainer.digest(ann_file), cracks=len(patches),
                                      eligible_line_pixels=len(self.lines.get(i, []))))
        if not self.cracks or not self.lines:
            raise ValueError("Required training stratum is empty")

    def __call__(self, tiles, rng, slot):
        if slot >= 3:
            return None
        kind = "crack" if slot < 2 else "background_line"
        pools = self.cracks if slot < 2 else self.lines
        indices = list(pools)
        index = indices[rng.integers(len(indices))]
        name, _, target, _ = tiles[index]
        if name != self.names[index]:
            raise ValueError("Different training sample order")
        candidates = pools[index]
        if slot < 2:
            candidates = candidates[rng.integers(len(candidates))]
        y, x = np.unravel_index(candidates[rng.integers(len(candidates))], target.shape)
        if bool(target[y, x]) != (slot < 2):
            raise ValueError("Chosen pixel disagrees with the reference")
        h, w = target.shape
        left = int(np.clip(x-rng.integers(WINDOW//4, 3*WINDOW//4), 0, w-WINDOW))
        top = int(np.clip(y-rng.integers(WINDOW//4, 3*WINDOW//4), 0, h-WINDOW))
        self.draws[kind, name] += 1
        return index, left, top


def sealed(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError(f"Run inputs changed since creation: {path}")
    else:
        write_json(path, data)


def combined_split(extra_manifest, directory):
    """Use the audited packet manifest and freeze both the original and the added input hashes."""
    base = read(SPLIT)
    extra = read(extra_manifest)
    if isinstance(extra, dict):
        extra = extra["records"]
    if not isinstance(extra, list) or not extra:
        raise ValueError("No reviewed additional tiles are present")
    all_rows = list(base)
    identities = {trainer.digest(Path(r["image"])) for r in base}
    for item in extra:
        image, ann = Path(item["image"]), Path(item["annotation"])
        image_sha = trainer.digest(image)
        if image_sha in identities or image_sha != item["image_sha256"] or trainer.digest(ann) != item["annotation_sha256"]:
            raise ValueError(f"Duplicate image or input digest mismatch: {image}")
        source = Path(item["source"])
        if not source.name.startswith("140110-0045-JZ01-BH01"):
            raise ValueError(f"Additional tile outside A east: {image}")
        x, y = item["xy"]
        labelme = read(ann)
        if wall_split(x, y, labelme["imageWidth"], labelme["imageHeight"]) != "train":
            raise ValueError(f"New tile outside training space: {image}")
        identities.add(image_sha)
        all_rows.append(dict(image=image.as_posix(), annotation=ann.as_posix(), xy=[x,y], split="train"))
    sealed(directory / "combined_split.json", all_rows)
    return directory / "combined_split.json"


def train(arm, extra_manifest):
    directory = OUT / arm
    directory.mkdir(parents=True, exist_ok=True)
    split = SPLIT if arm == "existing_targeted" else combined_split(extra_manifest, directory)
    sampler = TargetedSampler(read(SPLIT)) if arm == "existing_targeted" else None
    if sampler is not None:
        sealed(directory / "sampling_population.json", sampler.geometry)
    for seed in SEEDS:
        folder = directory / f"seed_{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        baseline_path = checkpoint_path("unet", seed)
        archived = read(baseline_path.with_name("metrics.json"))
        if (trainer.digest(baseline_path), trainer.digest(SPLIT), seed) != (
                archived["checkpoint_sha256"], archived["split_sha256"], archived["seed"]):
            raise ValueError("Archived paired baseline provenance mismatch")
        record = dict(arm=arm, seed=seed, split_sha256=trainer.digest(split),
                      baseline=baseline_path.as_posix(), baseline_sha256=archived["checkpoint_sha256"],
                      protocol_sha256=trainer.digest(OUT/"protocol.md"),
                      trainer_sha256=trainer.digest(Path(trainer.__file__)), runner_sha256=trainer.digest(Path(__file__)),
                      additional_manifest_sha256=trainer.digest(extra_manifest) if extra_manifest else None,
                      epochs=16, steps=24, batch=8, baseline_positive_weight=archived["pos_weight"])
        sealed(folder / "run.json", record)
        metrics = folder / "metrics.json"
        if metrics.is_file():
            saved = read(metrics)
            if (saved["split_sha256"], saved["checkpoint_sha256"]) != (record["split_sha256"], trainer.digest(folder/"weights.pth")):
                raise ValueError(f"Different saved training run: {folder}")
            continue
        if sampler is not None:
            sampler.draws.clear()
        trainer.main(["--out", str(folder), "--seed", str(seed)], crop_sampler=sampler,
                     sampling_description=SAMPLING if sampler else trainer.DEFAULT_SAMPLING,
                     split_file=split, fixed_pos_weight=archived["pos_weight"])
        if sampler is not None:
            counts = {kind: {name: n for (k, name), n in sampler.draws.items() if k == kind}
                      for kind in ("crack", "background_line")}
            if [sum(values.values()) for values in counts.values()] != [768, 384]:
                raise RuntimeError("Unexpected sampling budget")
            write_json(folder / "sampling_counts.json", dict(regular=1920, targeted=counts, total=3072))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("existing_targeted", "extra_reviewed"))
    parser.add_argument("--extra-manifest", type=Path)
    args = parser.parse_args()
    if (args.arm == "extra_reviewed") != bool(args.extra_manifest):
        parser.error("Provide --extra-manifest for the additional-reviewed-data arm only")
    cv2.setNumThreads(1)
    train(args.arm, args.extra_manifest)
