"""Fix a second, nonoverlapping sample in building B and a blinded reviewer subset."""

import csv
import hashlib
import json
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from training.prepare_mural_review import manifest, write_image


OLD = Path("mural_dataset_external/141122-0144")
PACKET = OLD.with_name("141122-0144_fixed_03")
OPERATOR = OLD.with_name("operator_review_01")
OUTPUT = Path("train_logs/mural_multiseed_v1")
SEED = 20261130
SIZE = 1024
GAP = 128


def separated(box, other):
    x, y, right, bottom = box
    a, b, c, d = other
    return right + GAP <= a or bottom + GAP <= b or c + GAP <= x or d + GAP <= y


def main():
    Image.MAX_IMAGE_PIXELS = None  # Known original wall mosaics in the project.
    with (OLD / "tiles.csv").open(encoding="utf-8-sig", newline="") as stream:
        previous = list(csv.DictReader(stream))
    rng = random.Random(SEED)
    (PACKET / "Images").mkdir(parents=True, exist_ok=True)
    (OPERATOR / "Images").mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows, strata, review_subset = [], [], []
    for source in sorted({r["source"] for r in previous}):
        wall = Path(source).stem.split("-")[3][:4]
        blocked = [(int(r["x0"]), int(r["y0"]), int(r["x1_exclusive"]), int(r["y1_exclusive"]))
                   for r in previous if r["source"] == source]
        with Image.open(source) as thumb:
            width, height = thumb.size
            thumb.draft("RGB", (1, 1))
            fg = np.asarray(thumb.convert("RGB")).max(axis=2) > 18
        fh, fw = fg.shape
        with Image.open(source) as original:
            for r in range(2):
                for c in range(2):
                    candidates = []
                    for y in range(height*r//2, height*(r+1)//2-SIZE+1, GAP):
                        for x in range(width*c//2, width*(c+1)//2-SIZE+1, GAP):
                            box = (x, y, x+SIZE, y+SIZE)
                            if not all(separated(box, old) for old in blocked):
                                continue
                            patch = fg[y*fh//height:(y+SIZE)*fh//height, x*fw//width:(x+SIZE)*fw//width]
                            if patch.mean() >= .98:
                                candidates.append(box)
                    initial_count = len(candidates)
                    names = []
                    for draw in range(1, 3):
                        candidates = [box for box in candidates if all(separated(box, old) for old in blocked)]
                        if not candidates:
                            raise ValueError(f"No eligible crop left in {wall} stratum {r+1},{c+1}")
                        box = rng.choice(candidates)
                        name = f"fresh_{wall}_r{r+1}c{c+1}_{draw}.png"
                        write_image(PACKET / "Images" / name, original.crop(box).convert("RGB"))
                        rows.append((name, source, *box))
                        blocked.append(box)
                        names.append(name)
                    strata.append(dict(wall=wall, row=r+1, col=c+1, initially_eligible=initial_count, tiles=names))
                    review_subset.append(rng.choice(names))
    manifest(PACKET, rows)
    protocol = dict(seed=SEED, wall_strata="2x2 per wall, two crops per stratum",
                    crop_size=SIZE, min_gap_from_previous_and_new_crops=GAP,
                    selection="Uniform seeded choices from a 128 px grid, >=98% nonblack foreground on JPEG preview; no disease labels or model outputs used.",
                    previous_manifest=str(OLD / "tiles.csv"), strata=strata)
    (PACKET / "sampling.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf8")
    rng.shuffle(review_subset)
    key = {f"operator_{i:02d}.png": name for i, name in enumerate(review_subset, 1)}
    with (OPERATOR / "tiles.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["filename", "sha256"])
        for blind_name, original_name in key.items():
            src = PACKET / "Images" / original_name
            dest = OPERATOR / "Images" / blind_name
            digest = hashlib.sha256(src.read_bytes()).hexdigest()
            if dest.exists():
                if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Existing operator image differs: {dest}")
            else:
                shutil.copyfile(src, dest)
            writer.writerow([blind_name, digest])
    (OUTPUT / "operator_reference_key.json").write_text(json.dumps(key, indent=2), encoding="utf8")
    print(f"{len(rows)} reference tiles, {len(key)} masked-name operator images")


if __name__ == "__main__":
    main()
