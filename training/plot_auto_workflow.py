"""Render held-out median-performance tiles by replaying recorded user-interface actions."""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch

from mural_auto_segmenter import MuralAutoSegmenter
from training.evaluate_auto_workflow import Corrector, Region, components, read_cohort
from training.finetune_mural import write_json
from training.summarize_auto_by_wall import by_wall


COLORS = {"reference": (81, 204, 147), "TP": (81, 204, 147), "FP": (246, 163, 78), "FN": (106, 167, 255)}


def tint(image, layers):
    out = image.copy()
    for mask, color in layers:
        out[mask] = np.rint(.40 * image[mask] + .60 * np.array(COLORS[color]))
    return out


def replay(tile, annotations, entries, auto, corrector):
    image = cv2.cvtColor(cv2.imread(tile["image"]), cv2.COLOR_BGR2RGB)
    truth = np.zeros(image.shape[:2], bool)
    for _, instance in annotations:
        h, w = instance.mask.shape
        truth[instance.y:instance.y+h, instance.x:instance.x+w] |= instance.mask.astype(bool)
    draft = auto.predict(image)
    regions = components(draft)
    changes = [r for r in entries if r["image"] == tile["image"] and "action" in r]
    if changes:
        corrector.set_image(image)
    for record in changes:
        mask = corrector.predict(record["points"], record["point_labels"])
        pred = Region.from_full_mask(mask)
        if record["action"] == "replace":
            regions[record["original_component"]-1] = pred
        elif record["action"] == "add":
            regions.append(pred)
        elif pred is not None:
            raise ValueError("Empty recorded action produced a nonempty mask")
    edited = np.zeros_like(truth)
    for component in regions:
        component.paste(edited)
    for name, pred in (("auto", draft), ("corrected", edited)):
        if (np.count_nonzero(truth) != tile[name]["gt_pixels"] or
                np.count_nonzero(pred) != tile[name]["pred_pixels"] or
                np.count_nonzero(pred & truth) != tile[name]["intersection"]):
            raise ValueError("Figure differs from the evaluated masks")
    return image, truth, draft, edited


def figure_groups(folder, batch):
    if batch:
        tiles = json.loads((folder/"tiles.json").read_bytes())
        entries = json.loads((folder/"instances.json").read_bytes())
        annotations, hashes, _ = read_cohort("batch", batch)
        if hashes != json.loads((folder/"summary.json").read_bytes())["images"]:
            raise ValueError("The batch images or annotations have changed since evaluation")
        walls = by_wall(folder, batch/"tiles.csv")["walls"]
        for i, (source, wall) in enumerate(walls.items(), 1):
            images = set(wall["images"])
            positive = [t for t in tiles if t["instances"] and Path(t["image"]).name in images]
            if positive:
                yield source, f"Wall {i} (positive)", positive, entries, annotations, "union_iou"
        healthy = [t for t in tiles if t["instances"] == 0]
        if healthy:
            yield "healthy_controls", "Healthy control", healthy, entries, annotations, "pred_pixels"
        return
    cohorts = {"east_test": "East holdout", "west_pilot": "West pilot", "west_controls": "Healthy control"}
    for cohort, name in cohorts.items():
        directory = folder / cohort
        tiles = json.loads((directory/"tiles.json").read_bytes())
        entries = json.loads((directory/"instances.json").read_bytes())
        key = "pred_pixels" if cohort == "west_controls" else "union_iou"
        yield cohort, name, tiles, entries, read_cohort(cohort, None)[0], key


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--auto-variant", default="unet", choices=("unet","sam-proposals"))
    parser.add_argument("--batch", type=Path, help="Labelled batch previously evaluated with --cohort batch")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    folder = Path("train_logs/mural_auto_v1/evaluation") / args.auto_variant / "workflow"
    if args.batch:
        folder /= args.batch.name
    groups = list(figure_groups(folder, args.batch))
    if args.auto_variant == "unet":
        auto = MuralAutoSegmenter()
    else:
        from mural_auto_proposals import SAMProposalSegmenter
        auto = SAMProposalSegmenter()
    corrector = Corrector()
    fig, axes = plt.subplots(len(groups), 4, figsize=(11, 2.6*len(groups)+0.4), squeeze=False)
    selected = {}
    for row, (cohort, name, tiles, entries, annotations, key) in enumerate(groups):
        eligible = [tile for tile in tiles if tile["auto"][key] is not None]
        ordered = sorted(eligible, key=lambda t: (t["auto"][key], t["image"]))
        tile = ordered[(len(ordered)-1)//2]
        selected[cohort] = dict(image=tile["image"], metric=key, order="lower median",
                                automatic=tile["auto"], edited=tile["corrected"], corrections=tile["corrections"])
        image, truth, draft, edited = replay(tile, annotations[Path(tile["image"])], entries, auto, corrector)
        axes[row, 0].imshow(image)
        axes[row, 1].imshow(tint(image, [(truth, "reference")]))
        for col, pred in ((2, draft), (3, edited)):
            axes[row, col].imshow(tint(image, [(truth & pred, "TP"), (~truth & pred, "FP"), (truth & ~pred, "FN")]))
        axes[row, 0].set_ylabel(name + "\n" + Path(tile["image"]).stem, fontsize=11)
        for ax in axes[row]:
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
    for ax, title in zip(axes[0], ("Original tile", "Reference damage", "Zero-click draft", "After simulated corrections")):
        ax.set_title(title, fontsize=12)
    handles = [Patch(color=np.array(COLORS[key])/255, label=label)
               for key, label in (("TP", "Reference / correctly predicted"), ("FP", "False positive"), ("FN", "Missed damage"))]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=.085, right=.99, top=.95, bottom=.07, wspace=.04, hspace=.045)
    fig.savefig(folder/"representative_tiles.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    write_json(folder/"figure_selection.json", selected)


if __name__ == "__main__":
    main()
