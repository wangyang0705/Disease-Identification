"""Score identical zero-click masks against both original and independent reader annotations."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from mural_auto_proposals import SAMProposalSegmenter
from training.evaluate_auto_workflow import evaluate_tile, read_cohort, summarize
from training.evaluate_mural import file_digest
from training.finetune_mural import write_json


ROOT = Path("train_logs/mural_auto_v1/evaluation/sam-proposals")
PACKET = Path("mural_dataset_west/second_reader")
KEY = Path("train_logs/west_pilot_01/second_reader_key.json")


class SharedPrediction:
    def __init__(self, model, image):
        self.image = image
        self.mask = model.predict(image)

    def predict(self, image):
        if not np.array_equal(image, self.image):
            raise ValueError("Reader images differ at pixel level")
        return self.mask


@torch.inference_mode()
def main():
    cv2.setNumThreads(2)
    lookup = json.loads(KEY.read_bytes())
    sources = {"a": {}, "b": {}}
    stored = {"a": {}, "b": {}}
    directory = ROOT / "auto_only" / PACKET.name
    hashes = {str(KEY): file_digest(KEY)}
    provenance = None
    for reader, name, folder in [("b", "batch", directory),
                                 ("a", "west_pilot", ROOT / "workflow/west_pilot"),
                                 ("a", "west_controls", ROOT / "workflow/west_controls")]:
        entries, inputs, manifest = read_cohort(name, PACKET)
        summary = json.loads((folder / "summary.json").read_bytes())
        if inputs != summary["images"] or file_digest(manifest) != summary["manifest_sha256"]:
            raise ValueError(f"Image, annotation or manifest changed for {folder}")
        if provenance is not None and provenance != summary["sha256"]:
            raise ValueError("Frozen automatic model or evaluation code differs across cohorts")
        provenance = summary["sha256"]
        for filename in ("tiles.json", "summary.json"):
            path = folder / filename
            hashes[str(path)] = file_digest(path)
        sources[reader].update(entries)
        stored[reader].update({Path(t["image"]): t for t in json.loads((folder / "tiles.json").read_bytes())})
    if set(lookup) != {p.name for p in sources["b"]} or len(set(lookup.values())) != len(lookup):
        raise ValueError("Reader key does not map all blind images one-to-one")
    model = SAMProposalSegmenter()
    cases = []
    tiles = {"a": [], "b": []}
    instances = {"a": [], "b": []}
    for blind, source in lookup.items():
        first, second = Path(source), PACKET / "Images" / blind
        frame = cv2.cvtColor(cv2.imread(str(first)), cv2.COLOR_BGR2RGB)
        shared = SharedPrediction(model, frame)
        case = dict(blind_image=blind, original_image=source,
                    mask_sha256=hashlib.sha256(shared.mask.tobytes()).hexdigest())
        for reader, image in (("a", first), ("b", second)):
            tile, records = evaluate_tile(image, sources[reader][image], shared, None)
            prior = stored[reader][image]
            if tile["auto"] != prior["auto"] or tile["instances"] != prior["instances"]:
                raise ValueError(f"Shared-mask evaluation disagrees with {image} archive")
            tiles[reader].append(tile)
            instances[reader].extend(records)
            case[reader] = dict(instances=tile["instances"], **tile["auto"])
        cases.append(case)
    result = dict(protocol="One native-resolution binary prediction per image, scored against both "
                  "independent references with class-agnostic one-to-one matching. Includes the agreed healthy tile.",
                  sources_sha256=hashes, results={r: summarize(tiles[r], instances[r], "auto") for r in tiles},
                  cases=cases)
    write_json(directory / "reference_comparison.json", result)
    for reader, stats in result["results"].items():
        print(reader, stats["instances"], stats["micro_pixel_iou"], [q["true_positive"] for q in stats["thresholds"]])


if __name__ == "__main__":
    main()
