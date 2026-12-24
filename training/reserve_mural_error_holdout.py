"""Register eight untouched future evaluation coordinates on the two building B walls."""

import csv
import hashlib
import io
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from training.prepare_external_repeat import OLD, PACKET, SIZE


SEED = 2026113001
SPACING = 512
GRID = 128
OUT = Path("train_logs/mural_error_analysis/reserve")
DIMS = {"BH01": (14995, 16805), "BH02": (14967, 16942)}
COORD_FIELDS = ("x0", "y0", "x1_exclusive", "y1_exclusive")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gap(a, b):
    return max(0, a[0]-b[2], b[0]-a[2], a[1]-b[3], b[1]-a[3])


def keep_fixed(path, contents):
    if path.exists():
        if path.read_bytes() != contents:
            raise ValueError(f"Existing registration differs from reconstructed bytes: {path}")
    else:
        with path.open("xb") as stream:
            stream.write(contents)


def sample():
    old_boxes = defaultdict(list)
    manifests = {}
    for folder, per_wall in ((OLD, 4), (PACKET, 8)):
        path = folder/"tiles.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if sorted(Counter(r["source"] for r in rows).values()) != [per_wall, per_wall]:
            raise ValueError(f"Unexpected count of source walls or excluded positions: {path}")
        manifests[path.as_posix()] = sha256(path)
        for r in rows:
            old_boxes[Path(r["source"])].append(tuple(int(r[k]) for k in COORD_FIELDS))
    rng = random.Random(SEED)
    sources, strata, reserved_rows = {}, [], []
    for source, blocked in sorted(old_boxes.items()):
        wall = source.stem.split("-")[3][:4]
        if not source.name.startswith("141122-0144-") or wall not in DIMS or len(set(blocked)) != 12:
            raise ValueError(f"Invalid or duplicated registered exclusions: {source}")
        with Image.open(source) as preview:
            width, height = preview.size
            if (width, height) != DIMS[wall]:
                raise ValueError(f"Unexpected original dimensions: {source}")
            preview.draft("RGB", (1, 1))
            foreground = np.asarray(preview.convert("RGB")).max(axis=2) > 18
        sources[source.as_posix()] = dict(width=width, height=height, sha256=sha256(source))
        for x, y, right, bottom in blocked:
            if (right-x, bottom-y) != (SIZE, SIZE) or not (0 <= x < right <= width and 0 <= y < bottom <= height):
                raise ValueError(f"Previous position outside wall bounds: {source} {(x, y)}")
        fh, fw = foreground.shape
        chosen = []
        for row in range(2):
            for col in range(2):
                eligible = []
                for y in range(height*row//2, height*(row+1)//2-SIZE+1, GRID):
                    for x in range(width*col//2, width*(col+1)//2-SIZE+1, GRID):
                        box = x, y, x+SIZE, y+SIZE
                        if any(gap(box, other) < SPACING for other in blocked+chosen):
                            continue
                        patch = foreground[y*fh//height:(y+SIZE)*fh//height, x*fw//width:(x+SIZE)*fw//width]
                        if patch.mean() >= .98:
                            eligible.append(box)
                if not eligible:
                    raise ValueError(f"No eligible position for {wall} quadrant {row+1},{col+1}")
                box = rng.choice(eligible)
                chosen.append(box)
                reserved_rows.append(dict(id=f"reserve_{wall}_r{row+1}c{col+1}", source=source.as_posix(),
                                          row=row+1, col=col+1, **dict(zip(COORD_FIELDS, box))))
                strata.append(dict(wall=wall, row=row+1, col=col+1, eligible=len(eligible)))
        if any(gap(box, other) < SPACING for i,box in enumerate(chosen) for other in blocked+chosen[:i]):
            raise ValueError(f"Insufficient spacing or duplicated position: {source}")
    if len(reserved_rows) != 8 or len({r["id"] for r in reserved_rows}) != 8:
        raise ValueError("Expected eight distinct reserved positions")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=reserved_rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(reserved_rows)
    content = stream.getvalue().encode("utf-8-sig")
    protocol = dict(status="Coordinates reserved on building B; prospective, unscored. No image crops, annotations or predictions.",
                    seed=SEED, building="141122-0144", crop_size=SIZE, minimum_axis_gap_px=SPACING,
                    grid_step=GRID, selection="One uniform seeded draw per quadrant from 128-pixel grids measured from the quadrant origin. "
                    "Prior positions and previously drawn boxes on the same wall are excluded, followed by a JPEG-preview "
                    "foreground test of >=98% pixels with maximum RGB channel >18. Only original wall JPEG previews and prior coordinates enter sampling.",
                    exclusion_manifest_sha256=manifests, sources=sources, strata=strata,
                    coordinate_manifest_sha256=hashlib.sha256(content).hexdigest())
    return content, json.dumps(protocol, ensure_ascii=False, indent=2).encode("utf8")


def main():
    Image.MAX_IMAGE_PIXELS = None  # Read the two known locally registered high-resolution originals.
    csv_content, protocol = sample()
    OUT.mkdir(exist_ok=True, parents=True)
    keep_fixed(OUT/"tiles.csv", csv_content)
    keep_fixed(OUT/"protocol.json", protocol)
    print(f"Verified eight reserved coordinates against 24 excluded positions. {OUT}")


if __name__ == "__main__":
    main()
