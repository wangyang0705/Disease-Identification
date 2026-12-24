"""Prepare fixed cross-building tiles and a blind second reading of existing tiles."""

import csv
import hashlib
import itertools
import json
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops


ROOT = Path("mural_dataset_west")
PILOT = ROOT / "pilot_01"
HEADER = ("filename", "source", "x0", "y0", "x1_exclusive", "y1_exclusive", "sha256")
SEED = 20261129


def write_image(path, crop):
    # An existing packet may already have been opened or annotated.
    if path.exists():
        with Image.open(path) as saved:
            if saved.size != crop.size or ImageChops.difference(saved.convert("RGB"), crop).getbbox():
                raise ValueError(f"Existing image differs from fixed crop: {path}")
    else:
        crop.save(path, "PNG")


def manifest(folder, rows):
    with (folder / "tiles.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        for row in rows:
            digest = hashlib.sha256((folder / "Images" / row[0]).read_bytes()).hexdigest()
            writer.writerow((*row, digest))
    shutil.copyfile(ROOT / "fixed_02/labelme.yaml", folder / "labelme.yaml")


def external():
    folder = Path("mural_dataset_external/141122-0144")
    images = folder / "Images"
    images.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    rows, strata = [], []
    sources = sorted(Path("mural_dataset_BZ/big-Images").glob("141122-0144-*.jpg"))
    if len(sources) != 2:
        raise ValueError("Expected both 141122-0144 wall photographs")
    for source in sources:
        wall_id = source.stem.split("-")[3][:4]
        with Image.open(source) as preview:
            width, height = preview.size
            preview.draft("RGB", (1, 1))
            foreground = np.asarray(preview.convert("RGB")).max(axis=2) > 18
        fh, fw = foreground.shape
        with Image.open(source) as wall:
            for r, c in itertools.product(range(2), range(2)):
                candidates = []
                for y in range(height*r//2, height*(r+1)//2-1023, 128):
                    for x in range(width*c//2, width*(c+1)//2-1023, 128):
                        patch = foreground[y*fh//height:(y+1024)*fh//height, x*fw//width:(x+1024)*fw//width]
                        if patch.mean() >= 0.98:
                            candidates.append((x, y))
                strata.append([wall_id, r+1, c+1, len(candidates)])
                if candidates:
                    x, y = rng.choice(candidates)
                    name = f"external_{wall_id}_r{r+1}c{c+1}.png"
                    box = (x, y, x+1024, y+1024)
                    write_image(images / name, wall.crop(box).convert("RGB"))
                    rows.append((name, source.as_posix(), *box))
    manifest(folder, rows)
    protocol = dict(seed=SEED, source_file_id="141122-0144", strata=strata,
                    sampling="2 by 2 spatial strata per original wall; all valid 1024 crops at 128 pixel steps; "
                             "uniform seeded draw per nonempty stratum of >=98% nonblack pixels in JPEG preview.",
                    role="cross-building external evaluation only",
                    building_relation="The project owner confirms that 141122-0144 and 140110-0045 are different buildings.",
                    manifest_sha256=hashlib.sha256((folder / "tiles.csv").read_bytes()).hexdigest())
    (folder / "sampling.json").write_text(json.dumps(protocol, indent=2), encoding="utf8")


def blind_review():
    folder = ROOT / "second_reader"
    images = folder / "Images"
    images.mkdir(parents=True, exist_ok=True)
    with (PILOT / "tiles.csv").open(encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))[1:]
    selected = []
    with (PILOT / "reviewed_no_damage/initial_01_to_04/tiles.csv").open(encoding="utf-8-sig") as handle:
        healthy = list(csv.reader(handle))[1:]
    # Include one previously negative case; keep first-reader polygons outside the reader folder.
    rng = random.Random(SEED)
    cases = [(PILOT / "Images", row[:6]) for row in rng.sample(rows, 5)]
    cases.append((PILOT / "reviewed_no_damage/initial_01_to_04", rng.choice(healthy)[:6]))
    rng.shuffle(cases)
    mapping = {}
    for i, (parent, row) in enumerate(cases, 1):
        name = f"review_{i:02d}.png"
        with Image.open(parent / row[0]) as im:
            write_image(images / name, im.convert("RGB"))
        selected.append((name, *row[1:]))
        mapping[name] = (parent / row[0]).as_posix()
    manifest(folder, selected)
    key = Path("train_logs/west_pilot_01/second_reader_key.json")
    key.write_text(json.dumps(mapping, indent=2), encoding="utf8")


if __name__ == "__main__":
    Image.MAX_IMAGE_PIXELS = None  # The two known high-resolution wall images in the local inventory.
    external()
    blind_review()
