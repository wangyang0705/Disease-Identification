"""Compare rectangle-initialized GrabCut and box-prompted SAM 2 on Building B."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from training.evaluate_auto_workflow import SAM_WEIGHTS
from training.evaluate_mural import file_digest, load_segmenter
from training.evaluate_mural_negative_clicks import cases
from training.finetune_mural import write_json


OUT = Path("train_logs/mural_classic_comparison")
METHODS = ("grabcut_rect", "sam2_box")
PADDING = 4
ITERATIONS = 5
SEED = 42


def geometry(target):
    h, w = target.shape
    x, y, bw, bh = cv2.boundingRect(target.view(np.uint8))
    if not bw:
        raise ValueError("Cannot generate a bounding box for an empty reference")
    left, top = max(0, x-PADDING), max(0, y-PADDING)
    right, bottom = min(w, x+bw+PADDING), min(h, y+bh+PADDING)
    return (left, top, right, bottom), (x-PADDING < 0 or y-PADDING < 0 or
                                        x+bw+PADDING > w or y+bh+PADDING > h)


def mask_scores(mask, target):
    tp = int(np.count_nonzero(mask & target))
    fp = int(np.count_nonzero(mask & ~target))
    fn = int(np.count_nonzero(~mask & target))
    return dict(tp=tp, fp=fp, fn=fn, iou=tp/(tp+fp+fn), dice=2*tp/(2*tp+fp+fn))


def grabcut_rect(bgr, box, target, pad):
    left, top, right, bottom = box
    rect = (left, top, right-left, bottom-top)
    labels = np.zeros(bgr.shape[:2], np.uint8)
    cv2.setRNGSeed(SEED)
    cv2.grabCut(bgr, labels, rect, np.zeros((1, 65)), np.zeros((1, 65)), ITERATIONS, cv2.GC_INIT_WITH_RECT)
    mask = (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)
    if pad:
        mask = mask[1:-1, 1:-1]
    return mask_scores(mask, target)


def summarize(rows):
    by_method = {}
    for name in METHODS:
        by_class = defaultdict(list)
        for item in rows:
            by_class[item["label"]].append(item[name]["iou"])
        means = {label: float(np.mean(values)) for label, values in sorted(by_class.items())}
        totals = {key: sum(row[name][key] for row in rows) for key in ("tp", "fp", "fn")}
        tp, fp, fn = totals.values()
        by_method[name] = dict(instance_mean_iou=float(np.mean([row[name]["iou"] for row in rows])),
                               instance_mean_dice=float(np.mean([row[name]["dice"] for row in rows])),
                               class_macro_iou=float(np.mean(list(means.values()))), iou_by_class=means,
                               empty_predictions=sum(row[name]["tp"]+row[name]["fp"] == 0 for row in rows),
                               pixel_counts=totals, pooled_precision=tp/max(1, tp+fp), pooled_recall=tp/(tp+fn))
    return by_method


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    groups, inputs, manifest, tile_count = cases("building_b")
    sources = [Path(__file__), Path("training/evaluate_mural_negative_clicks.py"),
               Path("training/evaluate_auto_workflow.py"), Path("sam2/sam2_image_predictor.py")]
    hashes = {s.name: file_digest(s) for s in sources}
    model = load_segmenter(SAM_WEIGHTS)
    rows, jobs = [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for path, items in sorted(groups.items()):
            bgr = cv2.imread(str(path))
            if bgr is None:
                raise OSError(f"Unable to read {path}")
            h, w = bgr.shape[:2]
            cached_padding = None
            for index, obj in items:
                mask = np.zeros((h, w), dtype=bool)
                mh, mw = obj.mask.shape
                mask[obj.y:obj.y+mh, obj.x:obj.x+mw] = obj.mask
                bbox, clipped = geometry(mask)
                left, top, right, bottom = bbox
                # A full-image box has no background samples for GrabCut. In that
                # exceptional case both methods receive the same 1px replicated rim.
                pad = int(bbox == (0, 0, w, h))
                if pad != cached_padding:
                    frame = cv2.copyMakeBorder(bgr, 1, 1, 1, 1, cv2.BORDER_REPLICATE) if pad else bgr
                    model.predictor.set_image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    cached_padding = pad
                box = (left+pad, top+pad, right+pad, bottom+pad)
                jobs.append(pool.submit(grabcut_rect, frame, box, mask, pad))
                sam_box = np.array([box[0], box[1], box[2]-1, box[3]-1], np.float32)
                predictions, _, _ = model.predictor.predict(box=sam_box, multimask_output=False)
                pred = predictions[0].astype(bool)
                if pad:
                    pred = pred[1:-1, 1:-1]
                rows.append(dict(image=path.as_posix(), target=index, label=obj.name,
                                 box_xyxy_exclusive=list(bbox), padding_clipped=bool(clipped),
                                 artificial_outer_rim=bool(pad), size_hw=[h, w], sam2_box=mask_scores(pred, mask)))
            print(f"Decoded {len(rows)} rectangle prompts", flush=True)
        for row, job in zip(rows, jobs):
            row["grabcut_rect"] = job.result()
    if len(rows) != sum(map(len, groups.values())):
        raise ValueError("Missing instances")
    if hashes != {s.name: file_digest(s) for s in sources}:
        raise RuntimeError("Rectangle evaluation code changed during evaluation")
    rows.sort(key=lambda row: (row["image"], row["target"]))
    summary = summarize(rows)
    report = dict(cohort="building_b_fixed_03", source_tiles=tile_count, positive_tiles=len(groups),
                  instances=len(rows), classes=dict(Counter(row["label"] for row in rows)),
                  protocol="One identical reference-derived bounding rectangle per target in the full native RGB "
                  "tile, tight foreground box padded by four native pixels on each side and clipped to tile "
                  "bounds. No point or mask input, no manual correction, no postprocessing. OpenCV uses x,y,w,h; "
                  "SAM receives the inclusive xyxy coordinates of the same pixel extent. Other annotated instances "
                  "count as false positives in that trial. Healthy tiles supply no instance to prompt.",
                  implementations=dict(grabcut="cv2.grabCut GC_INIT_WITH_RECT; five iterations, seed 42, hard "
                                               "background outside box, native BGR; no foreground/background scribbles",
                                       sam="deployed fine-tuned SAM 2.1-L predictor.predict(box, "
                                           "multimask_output=False); native RGB, no output clipping to the box"),
                  rectangles_clipped=sum(r["padding_clipped"] for r in rows),
                  full_image_rims=sum(r["artificial_outer_rim"] for r in rows),
                  manifest_sha256=file_digest(manifest), source_sha256=inputs, checkpoint=SAM_WEIGHTS.as_posix(),
                  checkpoint_sha256=file_digest(SAM_WEIGHTS), code_sha256=hashes, opencv=cv2.__version__,
                  torch_version=torch.__version__, summary=summary, cases=rows)
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "rectangular_building_b.json", report)
    for name, stats in summary.items():
        print(name, stats, flush=True)


if __name__ == "__main__":
    main()
