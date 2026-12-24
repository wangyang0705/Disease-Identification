"""Prepare or validate newly selected, previously unlabelled parts of the A east training wall."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from training.finetune_mural import wall_split
from training.train_mural_auto import LABELS


ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / "mural_dataset_east/train_supplement_01"
SPLIT = ROOT / "train_logs/mural_decoder_v1/decoder/split.json"
REGISTERED = ROOT / "train_logs/mural_decoder_v1/sources.json"
SIDE = 1024
# Chosen on the RGB training wall only after screening linear texture, painted
# structures and uneven background. These coordinates describe no ground truth.
SITES = [(128, 12160), (256, 13568), (8192, 1792), (4480, 1024),
         (4736, 10880), (6016, 10880), (6784, 13440), (5504, 13568)]


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    content = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    temp = path.with_suffix(".tmp")
    temp.write_text(content, encoding="utf8")
    temp.replace(path)


def gap(x, y, side, bx, by):
    # Negative means both axes overlap. A positive value separates one full axis.
    return max(x-bx-SIDE, bx-x-side, y-by-SIDE, by-y-side)


def shape_keys(annotation):
    return {(s["label"], s.get("group_id"), tuple(map(tuple, s["points"]))) for s in annotation["shapes"]}


def buffer_sites(rows, size=512):
    """Exact feasibility test in original coordinates for fully annotated but unused training pixels."""
    used = [r["xy"] for r in rows if r["split"] in ("train", "val", "test")]
    free = []
    for row in rows:
        if row["split"] != "buffer":
            continue
        left, top = row["xy"]
        # The training partition and the old rectangles induce constant cells in
        # start-coordinate space. Borders count as allowed (zero separating gap).
        xs = {left, left+SIDE-size, 2008-size, 4146, 9684-size, 1616}
        ys = {top, top+SIDE-size, 8784}
        for x, y in used:
            xs.update((x-size, x+SIDE))
            ys.update((y-size, y+SIDE))
        for x in xs:
            if not left <= x <= left+SIDE-size:
                continue
            for y in ys:
                if (top <= y <= top+SIDE-size and wall_split(x, y, size, size) == "train"
                        and all(gap(x, y, size, bx, by) >= 0 for bx, by in used)):
                    free.append((row["image"], x, y))
    return free


def audit_existing(rows):
    registered = {r["sha256"]: r for r in read(REGISTERED)}
    canonical = {r["annotation"] for r in rows}
    if canonical != {r["annotation"] for r in registered.values()}:
        raise ValueError("Registered tiles differ from the original spatial split")
    seen = set()
    versions = Counter()
    folders = [(ROOT / "mural_dataset/JSON", ROOT / "mural_dataset/Images"),
               (ROOT / "mural_dataset_BZ/Images", ROOT / "mural_dataset_BZ/Images")]
    counts = {}
    for annotations, images in folders:
        files = sorted(annotations.glob("*.json"))
        counts[annotations.relative_to(ROOT).as_posix()] = len(files)
        for ann in files:
            bgr = cv2.imdecode(np.fromfile(images / f"{ann.stem}.png", dtype=np.uint8), cv2.IMREAD_COLOR)
            key = hashlib.sha256(bgr.data).hexdigest()
            if key not in registered:
                raise ValueError(f"Extra existing source needs provenance review: {ann}")
            if key in seen:
                baseline = shape_keys(read(ROOT / registered[key]["annotation"]))
                second = shape_keys(read(ann))
                versions["identical_polygons" if baseline == second else "different_polygons"] += 1
                versions["unique_crack_polygons_in_duplicate_version"] += sum(
                    shape[0] == "crack" for shape in second - baseline)
            seen.add(key)
    if seen != set(registered):
        raise ValueError("Previously registered annotation or image missing")
    if any(len([m for m in r["matches"] if Path(m["source"]).name.startswith("140110-0045-JZ01-BH01")]) != 1
           for r in registered.values()):
        raise ValueError("An existing source no longer has unique A-east provenance")
    if buffer_sites(rows):
        raise ValueError("Previously unused expert-labelled area exists in the buffer. Reassess the supplement.")
    return dict(annotation_file_counts=counts, unique_decoded_bgr_images=len(seen),
                primary_source_if_duplicate="mural_dataset/JSON", overlap_comparison=dict(versions),
                original_split=dict(Counter(r["split"] for r in rows)),
                bz_pngs=len(list(folders[1][1].glob("*.png"))), new_complete_training_tiles=0,
                completely_unused_512px_training_windows_within_buffer_tiles=0,
                context="Processed masks and classification feedback crops derive from source tiles. "
                        "A-west and B annotations are evaluation sources. The full-wall backup JSON "
                        "has no shapes or explicit healthy review.")


def geometry():
    rows = read(SPLIT)
    held_out = [r for r in rows if r["split"] in ("val", "test")]
    for i, (x, y) in enumerate(SITES, 1):
        all_gap = min(gap(x, y, SIDE, *r["xy"]) for r in rows)
        held_gap = min(gap(x, y, SIDE, *r["xy"]) for r in held_out)
        new_gap = min(gap(x, y, SIDE, a, b) for a, b in SITES if (a, b) != (x, y))
        if wall_split(x, y, SIDE, SIDE) != "train" or all_gap < 64 or held_gap < 512 or new_gap < 64:
            raise ValueError(f"Site {i} violates training or gap rules: {(all_gap, held_gap, new_gap)}")
        yield f"east_train_{i:02d}.png", x, y, all_gap, held_gap, new_gap


def prepare():
    rows = read(SPLIT)
    audit = audit_existing(rows)
    source, = (ROOT / "mural_dataset_BZ/big-Images").glob("140110-0045-JZ01-BH01*.jpg")
    source_rel = source.relative_to(ROOT).as_posix()
    source_sha = digest(source)
    images = PACKET / "Images"
    images.mkdir(parents=True, exist_ok=True)
    spec = []
    Image.MAX_IMAGE_PIXELS = None  # Known local full-wall orthophoto.
    with Image.open(source) as wall:
        for name, x, y, all_gap, held_gap, new_gap in geometry():
            if x < 0 or y < 0 or x+SIDE > wall.width or y+SIDE > wall.height:
                raise ValueError("Crop exceeds wall bounds")
            crop = wall.crop((x, y, x+SIDE, y+SIDE)).convert("RGB")
            image = images / name
            if image.exists():
                with Image.open(image) as old:
                    if not np.array_equal(np.asarray(old.convert("RGB")), np.asarray(crop)):
                        raise ValueError(f"Existing image differs: {image}")
            else:
                crop.save(image)
            spec.append(dict(image=image.relative_to(ROOT).as_posix(), source=source_rel, x=x, y=y,
                             width=SIDE, height=SIDE, image_sha256=digest(image), source_sha256=source_sha,
                             gap_all_original_tiles=all_gap, gap_original_val_test=held_gap, gap_new_sites=new_gap))
    tmp = PACKET / "tiles.tmp"
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=spec[0].keys())
        writer.writeheader()
        writer.writerows(spec)
    tmp.replace(PACKET / "tiles.csv")
    config = ROOT / "mural_dataset_west/fixed_02/labelme.yaml"
    (PACKET / "labelme.yaml").write_bytes(config.read_bytes())
    write_json(PACKET / "audit.json", dict(existing=audit, registration_sha256=digest(REGISTERED),
               spatial_split_sha256=digest(SPLIT), packet_sha256=digest(PACKET/"tiles.csv"),
               sampling="Training-only purposive sample. Existing disease labels/predictions were not "
                        "used to label new images. Candidates were screened on A east RGB for elongated "
                        "dark texture, motifs and uneven tone, followed by visual selection. New regions "
                        "are not an unbiased disease prevalence or test set.", source=source_rel,
               source_sha256=source_sha, tiles=len(spec)))
    print("Prepared", len(spec), "unlabelled A-east training sites. Existing image deduplication:", audit)


def validate():
    audit = read(PACKET / "audit.json")
    with (PACKET / "tiles.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if (digest(PACKET / "tiles.csv") != audit["packet_sha256"] or digest(SPLIT) != audit["spatial_split_sha256"]
            or digest(ROOT / audit["source"]) != audit["source_sha256"]):
        raise ValueError("Source, packet or spatial split changed")
    recorded = [(Path(r["image"]).name, int(r["x"]), int(r["y"])) for r in rows]
    if recorded != [item[:3] for item in geometry()]:
        raise ValueError("Packet coordinates differ from audited A training coordinates")
    records, missing = [], []
    counts = Counter()
    for row in rows:
        image = ROOT / row["image"]
        if digest(image) != row["image_sha256"]:
            raise ValueError(f"Unexpected image bytes: {image.name}")
        ann = image.with_suffix(".json")
        if not ann.exists():
            missing.append(ann.name)
            continue
        data = read(ann)
        if (Path(data["imagePath"]).name != image.name or
                (data["imageWidth"], data["imageHeight"]) != (SIDE, SIDE)):
            raise ValueError(f"Annotation image or size mismatch: {ann.name}")
        healthy = data.get("flags", {}).get("reviewed_no_damage", False)
        if type(healthy) is not bool or bool(data["shapes"]) == healthy:
            raise ValueError(f"Supply polygons or explicitly check reviewed_no_damage: {ann.name}")
        for shape in data["shapes"]:
            label = shape["label"]
            xy = np.asarray(shape["points"], dtype=float)
            if (label not in LABELS or shape.get("shape_type") != "polygon"
                    or xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 3 or not np.isfinite(xy).all()
                    or np.any((xy < 0) | (xy > SIDE)) or cv2.contourArea(xy.astype(np.float32)) <= 0):
                raise ValueError(f"Invalid polygon or disease class: {ann.name}")
            # Coordinates on the outer border are valid continuous image coordinates;
            # verify the actual trainer's rounded polygon covers at least one native pixel.
            target = np.zeros((SIDE, SIDE), np.uint8)
            cv2.fillPoly(target, [np.rint(xy).astype(np.int32)], 1)
            if not target.any():
                raise ValueError(f"Polygon has no foreground inside the image: {ann.name}")
            counts[label] += 1
        records.append(dict(image=row["image"], annotation=ann.relative_to(ROOT).as_posix(), split="train",
                            source=row["source"], xy=[int(row["x"]), int(row["y"])],
                            image_sha256=row["image_sha256"], annotation_sha256=digest(ann),
                            reviewed_no_damage=bool(healthy), polygons=len(data["shapes"])))
    if missing:
        raise SystemExit(f"Awaiting human annotation ({len(missing)}/{len(rows)} PNGs): " + ", ".join(missing))
    write_json(PACKET / "train_manifest.json", records)
    print("Validated", len(records), "training tiles and polygon counts", dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "validate"])
    if parser.parse_args().action == "prepare":
        prepare()
    else:
        validate()
