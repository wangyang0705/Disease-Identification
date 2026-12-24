"""Evaluate the frozen SAM 3 interactive image model on paired west-wall point prompts."""

import argparse
import json
import os
import sys
import tempfile
import warnings
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from mural_point_postprocessing import postprocess_point_mask
from training.evaluate_mural import file_digest, summarize
from training.evaluate_west_pilot import PILOT, load_tiles
from training.finetune_mural import write_json


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sam3-root", required=True, type=Path,
                        help="SAM 3 source checkout with checkpoints/sam3.pt")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path, default=Path("train_logs/west_pilot_01/sam3_interactive.json"))
    args = parser.parse_args()
    source = args.sam3_root.resolve()
    sys.path.insert(0, str(source))
    os.environ.setdefault("TRITON_HOME", str(Path(tempfile.gettempdir()) / "mural-sam3-triton"))
    warnings.filterwarnings("error", message=r"(?s).*Skipping the post-processing step.*")
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    checkpoint = args.checkpoint or source / "checkpoints/sam3.pt"
    cv2.setNumThreads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_sam3_image_model(bpe_path=str(source / "sam3/assets/bpe_simple_vocab_16e6.txt.gz"),
                                   checkpoint_path=str(checkpoint), load_from_HF=False,
                                   enable_inst_interactivity=True, device=device)
    processor = Sam3Processor(model, device=device)
    tiles, images = load_tiles(PILOT)
    paired = json.loads(Path("train_logs/west_pilot_01/current_gui.json").read_bytes())
    known = {(r["image"], tuple(r["shape_indices"]), r["clicks"]): r for r in paired["finetuned"]["instances"]}
    values = {stage: {n: defaultdict(list) for n in (1, 3)} for stage in ("raw", "gui")}
    records = []
    for image, samples in tiles.items():
        with Image.open(image) as rgb:
            state = processor.set_image(rgb.convert("RGB"))
        for shape_ids, sample in samples:
            for clicks in (1, 3):
                gt, points, labels = sample.tensors(clicks, False)
                original = known[image.name, tuple(shape_ids), clicks]
                if not np.array_equal(original["points"], points) or not np.array_equal(original["labels"], labels):
                    raise ValueError(f"Prompt mismatch for {image}, polygon indices {shape_ids}")
                masks, _, _ = model.predict_inst(state, point_coords=np.array(points, np.float32),
                                                 point_labels=np.array(labels, np.int32), multimask_output=False)
                raw = masks[0].astype(bool)
                if raw.shape != gt.shape:
                    raise ValueError(f"Unexpected prediction shape for {image}")
                final = postprocess_point_mask(raw, gt.shape, points, labels)
                record = dict(image=image.name, shape_indices=shape_ids, label=sample.name, clicks=clicks,
                              points=points, labels=labels)
                for stage, pred in (("raw", raw), ("gui", final)):
                    score = np.count_nonzero(gt & pred) / np.count_nonzero(gt | pred)
                    values[stage][clicks][sample.name].append(score)
                    record[stage] = {"iou": score, "pixels": int(pred.sum())}
                records.append(record)
        print(f"{image.name} evaluated", flush=True)
    if len(records) != len(known):
        raise ValueError("Paired benchmark did not cover every reference prompt")
    write_json(args.out, dict(protocol="Frozen SAM 3 interactive head, single mask, identical paired points. "
                              "GUI column uses the same postprocessing as the SAM 2 comparisons.",
                              checkpoint=str(checkpoint), sha256=file_digest(checkpoint), device=device,
                              torch_version=torch.__version__,
                              implementation_sha256={f: file_digest(source / f) for f in
                                  ("sam3/model_builder.py", "sam3/model/sam3_image.py", "sam3/model/sam1_task_predictor.py")},
                              images=images, metrics={s: summarize(v) for s, v in values.items()}, instances=records))


if __name__ == "__main__":
    main()
