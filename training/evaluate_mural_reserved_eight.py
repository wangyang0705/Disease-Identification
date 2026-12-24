"""Freeze the matched old/new automatic pipelines before releasing the eight B images for reading."""

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from PIL import Image

from mural_auto_proposals import SAMProposalSegmenter
from mural_auto_segmenter import MuralAutoSegmenter
from training.evaluate_auto_workflow import SAM_WEIGHTS, evaluate_tile, summarize
from training.evaluate_external_repeat import SavedMask
from training.evaluate_mural import file_digest
from training.evaluate_mural_multiseed import SEEDS, checkpoint_path, summarize_tiles
from training.evaluate_west_pilot import load_tiles
from training.finetune_mural import write_json
from training.prepare_mural_review import manifest


ROOT = Path("train_logs/mural_auto_data_experiment")
GATE = ROOT / "extra_reviewed/validation_gate.json"
OUT = ROOT / "building_b_reserved_08"
RESERVE = Path("train_logs/mural_error_analysis/reserve")
ARMS = ("original", "extra_reviewed")
COORDS = ("x0", "y0", "x1_exclusive", "y1_exclusive")


def read(path):
    return json.loads(path.read_bytes())


def selected_weights():
    if not GATE.is_file():
        raise ValueError("建筑 A 新人工标注对照尚无验证报告，B 预留坐标未启用。")
    gate = read(GATE)
    if gate["arm"] != "extra_reviewed" or gate["validation_cohort"] != "east_val" or gate["passed"] is not True:
        raise ValueError("新增人工标注组尚未通过预定的 A 验证条件，B 预留坐标未启用。")
    seed = gate["selected_seed"]
    if seed not in SEEDS or Path(gate["sam_checkpoint"]).resolve() != SAM_WEIGHTS.resolve():
        raise ValueError("Unexpected selected seed or SAM weights")
    weights = {"original": checkpoint_path("unet", seed), "extra_reviewed": Path(gate["checkpoint"])}
    if weights["original"].resolve() == weights["extra_reviewed"].resolve():
        raise ValueError("Expected two different U-Net checkpoints")
    for arm, path in weights.items():
        metrics = read(path.with_name("metrics.json"))
        if metrics["seed"] != seed or file_digest(path) != metrics["checkpoint_sha256"]:
            raise ValueError(f"Training provenance mismatch: {path}")
    if (file_digest(weights["extra_reviewed"]) != gate["checkpoint_sha256"] or
            file_digest(SAM_WEIGHTS) != gate["sam_checkpoint_sha256"]):
        raise ValueError("The model changed after A validation")
    return seed, weights


def prepare_packet(packet):
    spec = read(RESERVE / "protocol.json")
    register = RESERVE / "tiles.csv"
    if file_digest(register) != spec["coordinate_manifest_sha256"]:
        raise ValueError("Reserved positions differ from the original registration")
    with register.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if (len(rows) != 8 or len(spec["sources"]) != 2 or len({r["id"] for r in rows}) != 8 or
            Counter(r["source"] for r in rows) != {src: 4 for src in spec["sources"]}):
        raise ValueError("Expected four fixed positions on each B wall")
    images = packet / "Images"
    images.mkdir(parents=True)
    output = []
    Image.MAX_IMAGE_PIXELS = None  # Only the two hash-verified orthomosaics are opened here.
    for source, meta in spec["sources"].items():
        if file_digest(Path(source)) != meta["sha256"]:
            raise ValueError(f"Registered source changed: {source}")
        with Image.open(source) as img:
            for r in (r for r in rows if r["source"] == source):
                box = tuple(int(r[k]) for k in COORDS)
                name = r["id"] + ".png"
                x, y, right, bottom = box
                if (Path(name).name != name or right-x != spec["crop_size"] or bottom-y != spec["crop_size"]
                        or not (0 <= x < right <= img.width and 0 <= y < bottom <= img.height)):
                    raise ValueError(f"Invalid registered crop: {name}")
                img.crop(box).convert("RGB").save(images / name)
                output.append((name, source, *box))
    manifest(packet, output)
    return [r[0] for r in output]


def check_frozen(folder):
    frozen = read(folder / "freeze.json")
    for name, checksum in frozen["files"].items():
        if file_digest(folder / name) != checksum:
            raise ValueError(f"Frozen evaluation input changed: {name}")
    return frozen


@torch.inference_mode()
def freeze():
    if OUT.exists():
        check_frozen(OUT)
        return
    seed, weights = selected_weights()
    ROOT.mkdir(parents=True, exist_ok=True)
    # The reader's image folder and both sets of pre-label predictions appear together.
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "batch"
        names = prepare_packet(stage / "annotation")
        model = SAMProposalSegmenter()
        for arm, path in weights.items():
            model.unet = MuralAutoSegmenter(path)
            dest = stage / "predictions" / arm
            dest.mkdir(parents=True)
            for name in names:
                with Image.open(stage / "annotation/Images" / name) as img:
                    rgb = np.array(img.convert("RGB"))
                mask = model.predict(rgb)
                if mask.dtype != bool or mask.shape != rgb.shape[:2]:
                    raise ValueError(f"Invalid native prediction: {arm}/{name}")
                Image.fromarray(mask.astype(np.uint8) * 255).save(dest / name)
        if Path(model.sam.loaded_weights_path).resolve() != SAM_WEIGHTS.resolve():
            raise ValueError("SAM did not load the frozen fine-tuned checkpoint")
        files = {p.relative_to(stage).as_posix(): file_digest(p) for p in stage.rglob("*") if p.is_file()}
        write_json(stage / "freeze.json", dict(
            seed=seed, completed_utc=datetime.now(timezone.utc).isoformat(), gate_sha256=file_digest(GATE),
            reservation_sha256=file_digest(RESERVE / "tiles.csv"), sam_sha256=file_digest(SAM_WEIGHTS),
            checkpoints={arm: dict(path=p.as_posix(), sha256=file_digest(p)) for arm, p in weights.items()},
            files=files))
        check_frozen(stage)
        stage.rename(OUT)
    print(f"Labelme images: {OUT / 'annotation/Images'}", flush=True)


def score():
    frozen = check_frozen(OUT)
    packet = OUT / "annotation"
    tiles, reference = load_tiles(packet)
    with (packet / "tiles.csv").open(encoding="utf-8-sig", newline="") as stream:
        walls = {r["filename"]: Path(r["source"]).stem for r in csv.DictReader(stream)}
    report = {}
    for arm in ARMS:
        rows, cases = [], []
        for path, entries in tiles.items():
            tile, targets = evaluate_tile(path, entries, SavedMask(OUT / "predictions" / arm / path.name), None)
            rows.append(tile)
            cases.extend(dict(image=tile["image"], **t) for t in targets)
        by_wall = {w: summarize_tiles([t for t in rows if walls[Path(t["image"]).name] == w])
                   for w in sorted(set(walls.values()))}
        report[arm] = dict(counts=summarize_tiles(rows), endpoints=summarize(rows, cases, "auto"),
                           walls=by_wall, tiles=rows, instances=cases)
    write_json(OUT / "scored.json", dict(freeze_sha256=file_digest(OUT / "freeze.json"),
               reference=reference, seed=frozen["seed"], arms=report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "score"))
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.action == "freeze":
        freeze()
    else:
        score()
