"""Recover tile provenance by matching annotated tiles to mural photographs."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def thumbnail(path):
    with Image.open(path) as image:
        image.draft("L", (1, 1))
        return np.asarray(image.convert("L"))


def source_matches(tile, references):
    fine = cv2.resize(tile, None, fx=1/8, fy=1/8, interpolation=cv2.INTER_AREA)
    coarse = cv2.resize(fine, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    matches = []
    for path, full, small in references:
        if any(a < b for a, b in zip(small.shape, coarse.shape)):
            continue
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(small, coarse, cv2.TM_CCOEFF_NORMED))
        if score < 0.72:
            continue
        x0, y0 = max(0, x*4-6), max(0, y*4-6)
        region = full[y0:y*4+fine.shape[0]+7, x0:x*4+fine.shape[1]+7]
        if any(a < b for a, b in zip(region.shape, fine.shape)):
            continue
        _, score, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(region, fine, cv2.TM_CCOEFF_NORMED))
        if score >= 0.90 and fine.std() > 4:
            matches.append(dict(source=path.as_posix(), xy=[8*(x0+dx), 8*(y0+dy)], ncc=round(score, 5)))
    return sorted(matches, key=lambda hit: -hit["ncc"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    Image.MAX_IMAGE_PIXELS = None  # Local, known full-wall photographs.
    cv2.setNumThreads(2)
    paths = sorted(Path("mural_dataset_BZ/big-Images").glob("*.jpg"))
    paths += sorted(Path("test_0019").glob("*.jpg"))
    paths += [Path("x-anylabeling-exif-backup/mural_damage.jpg")]
    references = []
    for path in paths:
        full = thumbnail(path)
        if min(full.shape) >= 128:
            references.append((path, full, cv2.resize(full, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)))
    entries = []
    seen = set()
    for annotations, images in [(Path("mural_dataset/JSON"), Path("mural_dataset/Images")),
                                (Path("mural_dataset_BZ/Images"), Path("mural_dataset_BZ/Images"))]:
        for ann in sorted(annotations.glob("*.json")):
            image_path = images / (ann.stem + ".png")
            pixels = cv2.imdecode(np.fromfile(image_path, np.uint8), cv2.IMREAD_COLOR)
            digest = hashlib.sha256(pixels).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
            matches = source_matches(gray, references)
            entries.append(dict(image=image_path.as_posix(), annotation=ann.as_posix(), sha256=digest, matches=matches))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf8")
    print(Counter(e["matches"][0]["source"] if e["matches"] else "unmatched" for e in entries))


if __name__ == "__main__":
    main()
