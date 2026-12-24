"""Fit a five-class mural crop classifier with spatially held-out east-wall regions.

Run from the project root with python -m training.train_east_classifier.
"""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision import models, transforms


CLASS_NAMES = {
    "paint_peeling": "颜料层脱落", "crack": "裂隙", "water_stain": "水渍",
    "plaster_peeling": "地仗层脱落", "mud_stain": "泥渍",
}
LABELS = list(CLASS_NAMES)


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def load_patches(rows, split, device):
    images, labels, ids = [], [], []
    resize = transforms.Resize((224, 224))
    for row in rows:
        if row["split"] != split:
            continue
        ann = json.loads(Path(row["annotation"]).read_bytes())
        groups = defaultdict(list)
        for i, s in enumerate(ann["shapes"], 1):
            if s["shape_type"] != "polygon" or s["label"] not in CLASS_NAMES:
                raise ValueError(f"Invalid instance in {row['annotation']} at {i}")
            key = ("shape", i) if s.get("group_id") is None else ("group", s["group_id"])
            groups[(s["label"], key)].append(np.rint(s["points"]).astype(np.int32))
        with Image.open(row["image"]) as original:
            rgb = original.convert("RGB")
            w, h = rgb.size
            if (w, h) != (ann["imageWidth"], ann["imageHeight"]):
                raise ValueError(f"Shape mismatch: {row['image']}")
            for (label, key), polys in groups.items():
                mask = np.zeros((h, w), np.uint8)
                for poly in polys:
                    cv2.fillPoly(mask, [poly], 1)
                x, y, mw, mh = cv2.boundingRect(mask)
                if not mw or not mh:
                    raise ValueError(f"Empty mask in {row['annotation']}, {key}")
                # Match auto_predict_disease_type: inclusive foreground bounds + 10 px.
                box = (max(0, x-10), max(0, y-10), min(w, x+mw+10), min(h, y+mh+10))
                patch = resize(rgb.crop(box))
                images.append(np.asarray(patch))
                labels.append(LABELS.index(label))
                ids.append((row["image"], str(key), label))
    data = torch.from_numpy(np.stack(images)).to(device).permute(0, 3, 1, 2)
    return data, torch.tensor(labels, device=device), ids


def prepare(batch, augment):
    x = batch.float().div_(255)
    if augment:
        def draw():
            return torch.rand((len(x), 1, 1, 1), device=x.device)
        x = torch.where(draw() < .5, x.flip(-1), x)
        # Moderate brightness/contrast perturbation leaves colour class cues intact.
        x = ((x - .5) * (.9 + draw() * .2) + .5 + (draw() - .5) * .12).clamp_(0, 1)
    mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
    std = x.new_tensor([.229, .224, .225])[None, :, None, None]
    return (x - mean) / std


@torch.no_grad()
def score(model, data, labels):
    model.eval()
    preds = torch.cat([model(prepare(chunk, False)).argmax(1) for chunk in data.split(64)]).cpu()
    labels = labels.cpu()
    cm = torch.bincount(labels * len(LABELS) + preds, minlength=len(LABELS)**2).view(len(LABELS), -1)
    hits = cm.diag()
    recall = hits / cm.sum(1).clamp_min(1)
    f1 = 2 * hits / (cm.sum(1) + cm.sum(0)).clamp_min(1)
    return {
        "accuracy": (hits.sum() / cm.sum()).item(), "macro_f1": f1.mean().item(),
        "per_class_recall": dict(zip(LABELS, recall.tolist())),
        "per_class_f1": dict(zip(LABELS, f1.tolist())),
        "class_counts": dict(zip(LABELS, cm.sum(1).tolist())),
        "confusion_true_rows_predicted_columns": cm.tolist(),
    }, preds.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("train_logs/east_classifier_v1"))
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ckpt = args.out / "disease_classifier.pth"
    if ckpt.exists():
        raise FileExistsError(f"Choose a new run folder to preserve {ckpt}")
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    cv2.setNumThreads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split_file = Path("train_logs/mural_decoder_v1/decoder/split.json")
    rows = json.loads(split_file.read_bytes())
    train, ytrain, _ = load_patches(rows, "train", device)
    val, yval, _ = load_patches(rows, "val", device)
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.requires_grad_(False)
    model.layer3.requires_grad_(True)
    model.layer4.requires_grad_(True)
    model.fc = nn.Linear(model.fc.in_features, len(LABELS))
    model.to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW([
        {"params": list(model.layer3.parameters()) + list(model.layer4.parameters()), "lr": .00012},
        {"params": model.fc.parameters(), "lr": .0006}], weight_decay=.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=.000015)
    counts = ytrain.bincount(minlength=len(LABELS))
    sample_weights = counts.float().pow(-.75)[ytrain]
    report = {
        "architecture": "ImageNet ResNet18; fine-tuned layer3, layer4 and fc, earlier BN frozen",
        "selection": "highest east-wall validation macro-F1 on human instance crops",
        "seed": args.seed, "epochs": args.epochs, "batch": 48, "sampling": "replacement, 1 / class_count^0.75",
        "source_split_sha256": digest(split_file), "class_order": LABELS, "torch": torch.__version__,
        "source_split": str(split_file), "train_counts": dict(zip(LABELS, counts.tolist())),
        "torch_device": str(device), "epochs_scored": [],
    }
    classes = list(CLASS_NAMES.values())
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.eval()
        model.layer3.train()
        model.layer4.train()
        model.fc.train()
        indices = torch.multinomial(sample_weights, math.ceil(len(ytrain)/48)*48, replacement=True)
        for ix in indices.split(48):
            pred = model(prepare(train[ix], True))
            loss = nn.functional.cross_entropy(pred, ytrain[ix], label_smoothing=.04)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        scheduler.step()
        metrics, _ = score(model, val, yval)
        report["epochs_scored"].append(metrics)
        print(f"Epoch {epoch} validation macro-F1 {metrics['macro_f1']:.4f}", flush=True)
        if metrics["macro_f1"] > best:
            best = metrics["macro_f1"]
            report["best_epoch"] = epoch
            checkpoint = {"epoch": epoch, "classes": classes, "class_to_idx": {k: i for i, k in enumerate(classes)},
                          "model_state_dict": model.state_dict(), "val_macro_f1": best}
            tmp = ckpt.with_suffix(".tmp")
            torch.save(checkpoint, tmp)
            tmp.replace(ckpt)
    model.load_state_dict(torch.load(ckpt, weights_only=True, map_location=device)["model_state_dict"], strict=True)
    test, ytest, ids = load_patches(rows, "test", device)
    report["test"], predicted = score(model, test, ytest)
    report["checkpoint_sha256"] = digest(ckpt)
    (args.out / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    with (args.out / "test_predictions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "instance_key", "truth", "predicted"])
        for data, idx in zip(ids, predicted):
            writer.writerow([*data, LABELS[idx]])
    print("East-wall test", report["test"], flush=True)


if __name__ == "__main__":
    main()
