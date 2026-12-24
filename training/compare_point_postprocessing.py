"""Compare the local point-segmentation rules on the frozen mural validation region."""

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from training.evaluate_mural import file_digest, load_segmenter
from training.finetune_mural import dataset, write_json


@torch.no_grad()
def main():
    run = Path("train_logs/mural_decoder_v1")
    weights = Path("mural_dataset/trained_sam2_model_best.pth")
    previous = json.loads((run / "comparison.json").read_bytes())
    digest = file_digest(weights)
    if digest != previous["deployment"]["sha256"]:
        raise ValueError("The active weights have changed since the original comparison.")
    cv2.setNumThreads(2)
    model = load_segmenter(weights)
    by_tile = defaultdict(list)
    for sample in dataset(run / "sources.json")[0]["val"]:
        by_tile[sample.tile].append(sample)
    results = []
    for tile, samples in by_tile.items():
        image = cv2.cvtColor(cv2.imread(tile), cv2.COLOR_BGR2RGB)
        model.predictor.set_image(image)
        for idx, sample in enumerate(samples):
            target, points, labels = sample.tensors(3, False)
            masks, _, _ = model.predictor.predict(np.array(points), np.array(labels), multimask_output=False)
            raw = masks[0] > 0
            clean = model.postprocess_point_mask(raw, sample.size, [], [])
                # Reproduce the GUI rule used in the original four-way comparison.
                current = model._apply_negative_constraints(clean, points, labels, radius=10)
            local = clean.astype(np.uint8)
            for point, label in zip(points, labels):
                if label == 0:
                    cv2.circle(local, tuple(point), 10, 0, -1)
            row = dict(tile=tile, instance_index=idx, disease=sample.name, points=points, labels=labels)
            for name, pred in (("raw", raw), ("clean", clean), ("current", current), ("local", local)):
                intersection = np.count_nonzero(target & pred)
                row[name] = dict(iou=intersection / np.count_nonzero(target | pred), empty=not pred.any())
            results.append(row)
    summary = {}
    for name in ("raw", "clean", "current", "local"):
        by_class = defaultdict(list)
        for row in results:
            by_class[row["disease"]].append(row[name]["iou"])
        means = {label: float(np.mean(scores)) for label, scores in by_class.items()}
        summary[name] = dict(macro_iou=float(np.mean(list(means.values()))), per_class=means,
                             empty=sum(row[name]["empty"] for row in results))
    report = dict(split="val", tiles=len(by_tile), instances=len(results), clicks=3,
                  weights_sha256=digest, summary=summary,
                  cleared_by_current=sum(not r["clean"]["empty"] and r["current"]["empty"] for r in results),
                  rows=results)
    write_json(run / "point_postprocessing_validation.json", report)
    print(len(results), summary, report["cleared_by_current"])


if __name__ == "__main__":
    main()
