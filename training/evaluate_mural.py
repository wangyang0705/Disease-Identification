"""Select mural weights on validation regions, then measure the held-out regions."""

import argparse
import hashlib
import os
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from sam2_segmenter import SAM2MuralSegmenter
from training.finetune_mural import dataset, write_json


def load_segmenter(path):
    if path is not None and not path.is_file():
        raise FileNotFoundError(path)
    segmenter = SAM2MuralSegmenter(finetuned_weights=str(path) if path else None)
    if path is None:
        segmenter.finetuned_weights = None
    if not segmenter.load_model():
        raise RuntimeError(f"Unable to initialize {path or 'official checkpoint'}")
    return segmenter


def summarize(values):
    result = {}
    for clicks, by_label in values.items():
        means = {name: float(np.mean(scores)) for name, scores in by_label.items()}
        result[clicks] = dict(per_class=means, macro=float(np.mean(list(means.values()))))
    result["selection_score"] = (result[1]["macro"] + result[3]["macro"]) / 2
    return result


@torch.no_grad()
def evaluate(path, samples):
    segmenter = load_segmenter(path)
    by_tile = defaultdict(list)
    for s in samples:
        by_tile[s.tile].append(s)
    raw = {1: defaultdict(list), 3: defaultdict(list)}
    gui = {1: defaultdict(list), 3: defaultdict(list)}
    parity = None
    for tile, group in by_tile.items():
        image = cv2.cvtColor(cv2.imread(tile), cv2.COLOR_BGR2RGB)
        segmenter.predictor.set_image(image)
        for s in group:
            for clicks in (1, 3):
                gt, coords, labels = s.tensors(clicks, False)
                masks, _, _ = segmenter.predictor.predict(np.array(coords), np.array(labels),
                                                          multimask_output=False)
                final = segmenter.postprocess_point_mask(masks[0], s.size, coords, labels)
                if parity is None:
                    normal = segmenter.segment_with_points(image, coords, labels)
                    if not np.array_equal(normal, final):
                        raise RuntimeError("Offline evaluation differs from the GUI entry point")
                    parity = hashlib.sha256(final).hexdigest()
                for values, pred in ((raw, masks[0] > 0), (gui, final)):
                    intersection = np.count_nonzero(gt & pred)
                    union = np.count_nonzero(gt | pred)
                    values[clicks][s.name].append(intersection / union)
    result = dict(raw=summarize(raw), gui=summarize(gui), example_mask_sha256=parity)
    print(path or "official", "instances", len(samples), "GUI scores",
          result["gui"][1]["macro"], result["gui"][3]["macro"], flush=True)
    return result


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4*1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--deploy", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    splits, _ = dataset(args.run/"sources.json")
    paths = {"official": None, "decoder": args.run/"decoder/weights.pth", "lora": args.run/"lora/weights.pth"}
    report = {"validation": {}, "test": {}}
    for name, path in paths.items():
        report["validation"][name] = evaluate(path, splits["val"])
        write_json(args.run/"comparison.json", report)
    winner = max(paths, key=lambda key: report["validation"][key]["gui"]["selection_score"])
    report["selected_on_validation"] = winner
    for name in dict.fromkeys(["official", winner]):
        report["test"][name] = evaluate(paths[name], splits["test"])
        write_json(args.run/"comparison.json", report)
    if args.deploy and winner != "official":
        source = paths[winner]
        destination = Path(SAM2MuralSegmenter().finetuned_weights)
        digest = file_digest(source)
        if not destination.exists() or file_digest(destination) != digest:
            with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as staging:
                temp = Path(staging.name)
            try:
                shutil.copyfile(source, temp)
                if file_digest(temp) != digest:
                    raise IOError("Deployed artifact checksum mismatch")
                if destination.exists():
                    backup = destination.with_name(f"{destination.stem}.{file_digest(destination)}.pth")
                    if not backup.exists():
                        os.link(destination, backup)
                temp.replace(destination)
            finally:
                temp.unlink(missing_ok=True)
        segmenter = SAM2MuralSegmenter()
        if not segmenter.load_model():
            raise RuntimeError("GUI default model failed to load")
        sample = splits["test"][0]
        _, points, labels = sample.tensors(1, False)
        rgb = cv2.cvtColor(cv2.imread(sample.tile), cv2.COLOR_BGR2RGB)
        mask = segmenter.segment_with_points(rgb, points, labels)
        expected = report["test"][winner]["example_mask_sha256"]
        if mask is None or hashlib.sha256(mask).hexdigest() != expected:
            raise RuntimeError("GUI default model output differs from the selected checkpoint")
        report["deployment"] = dict(path=destination.name, sha256=digest, example_mask_sha256=expected)
        write_json(args.run/"comparison.json", report)
    print("Selected", winner, flush=True)


if __name__ == "__main__":
    main()
