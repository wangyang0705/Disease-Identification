"""Score the installed classifier on manual and point-prompted west-wall masks."""

import argparse
import contextlib
import io
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from mural_app import DEFAULT_CLASSIFIER, SAM2MuralApp
from training.evaluate_mural import file_digest, load_segmenter
from training.evaluate_west_pilot import load_tiles
from training.finetune_mural import write_json


LABELS = {"water_stain": "水渍", "paint_peeling": "颜料层脱落",
          "plaster_peeling": "地仗层脱落", "mud_stain": "泥渍", "crack": "裂隙"}


def classify(app, mask, points=None, labels=None):
    if not mask.any():
        return None
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        result = app.auto_predict_disease_type(mask, points=points, labels=labels)
    if result is None:
        raise RuntimeError(f"GUI prediction failed: {log.getvalue()}")
    return result[0]


def metrics(rows, column):
    names = list(LABELS.values())
    matrix = {name: dict.fromkeys([*names, "无掩膜"], 0) for name in names}
    for row in rows:
        matrix[row["truth"]][row[column] or "无掩膜"] += 1
    scores = {}
    for name in names:
        tp = matrix[name][name]
        predicted = sum(counts[name] for counts in matrix.values())
        support = sum(matrix[name].values())
        scores[name] = {"support": support, "predicted": predicted, "correct": tp,
                        "recall": tp / support if support else None,
                        "f1": 2*tp/(predicted+support) if predicted+support else None}
    return {"correct": sum(v["correct"] for v in scores.values()),
            "accuracy": sum(v["correct"] for v in scores.values()) / len(rows),
            "macro_f1": float(np.mean([v["f1"] for v in scores.values() if v["support"]])),
            "per_class": scores, "confusion": matrix}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classifier", type=Path, default=Path(DEFAULT_CLASSIFIER))
    parser.add_argument("--out", type=Path, default=Path("train_logs/west_pilot_01/east_five_class.json"))
    args = parser.parse_args()
    cv2.setNumThreads(2)
    run = Path("train_logs/west_pilot_01")
    reference = json.loads((run / "current_gui.json").read_bytes())
    tiles, files = load_tiles()
    if files != reference["images"]:
        raise ValueError("Pilot annotations or images differ from the segmentation evaluation")
    weights = Path("mural_dataset/trained_sam2_model_best.pth")
    if file_digest(weights) != reference["sha256"]["finetuned"]:
        raise ValueError("Deployed segmentation weights have changed")
    model = load_segmenter(weights)
    app = SAM2MuralApp.__new__(SAM2MuralApp)
    app.cls_device = "cuda" if torch.cuda.is_available() else "cpu"
    app._load_disease_classifier(args.classifier)
    if app.cls_model is None:
        raise RuntimeError("Could not initialize the deployed classifier")
    refs = {(r["image"], tuple(r["shape_indices"]), r["clicks"]): r
            for r in reference["finetuned"]["instances"]}
    feedback = Path("classifier_feedback.jsonl")
    feedback_hash = file_digest(feedback)
    rows = []
    for image, instances in tiles.items():
        app.original_image = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2RGB)
        model.predictor.set_image(app.original_image)
        for ids, sample in instances:
            gt, _, _ = sample.tensors(1, False)
            row = dict(image=image.name, shape_indices=ids, truth=LABELS[sample.name],
                       manual=classify(app, gt))
            for clicks in (1, 3):
                _, points, labels = sample.tensors(clicks, False)
                masks, _, _ = model.predictor.predict(np.array(points), np.array(labels), multimask_output=False)
                pred = model.postprocess_point_mask(masks[0], sample.size, points, labels)
                ref = refs[image.name, tuple(ids), clicks]
                iou = np.count_nonzero(pred & gt) / np.count_nonzero(pred | gt)
                if points != [tuple(p) for p in ref["points"]] or labels != ref["labels"] or not np.isclose(iou, ref["gui"]["iou"], atol=1e-7, rtol=0):
                    raise RuntimeError(f"Prompts or mask differ from prior evaluation on {image.name} {ids}")
                row[f"gui_{clicks}"] = classify(app, pred, points, labels)
            rows.append(row)
    if file_digest(feedback) != feedback_hash:
        raise RuntimeError("Feedback file changed during the run")
    report = dict(outputs=app.cls_class_to_idx, class_counts=dict(Counter(r["truth"] for r in rows)),
                  classifier_sha256=file_digest(args.classifier),
                  segmenter_sha256=reference["sha256"]["finetuned"], feedback_sha256=feedback_hash,
                  pilot_reference_sha256=file_digest(run / "current_gui.json"),
                  manual_mask_prompts="none", predicted_mask_prompts="as recorded in current_gui.json",
                  metrics={key: metrics(rows, key) for key in ("manual", "gui_1", "gui_3")},
                  instances=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, report)
    print({k: (v["accuracy"], v["macro_f1"]) for k, v in report["metrics"].items()})


if __name__ == "__main__":
    main()
