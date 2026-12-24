"""Train a disease/background ResNet18 U-Net using the frozen east-wall spatial split."""

import argparse
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from mural_auto_segmenter import MuralUNet, WINDOW, STRIDE, probability_regions


LABELS = {"water_stain", "paint_peeling", "plaster_peeling", "mud_stain", "crack"}
THRESHOLDS = np.arange(2, 18, 2, dtype=np.float32) / 20


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def load_tiles(rows, split):
    tiles = []
    labels = Counter()
    for row in rows:
        if row["split"] != split:
            continue
        ann = json.loads(Path(row["annotation"]).read_bytes())
        with Image.open(row["image"]) as source:
            image = np.asarray(source.convert("RGB"))
        if image.shape[:2] != (ann["imageHeight"], ann["imageWidth"]) or min(image.shape[:2]) < WINDOW:
            raise ValueError(f"Invalid image dimensions in {row['image']}")
        mask = np.zeros(image.shape[:2], np.uint8)
        centers = []
        for shape in ann["shapes"]:
            if shape["shape_type"] != "polygon" or shape["label"] not in LABELS:
                raise ValueError(f"Unsupported annotation in {row['annotation']}")
            points = np.rint(shape["points"]).astype(np.int32)
            cv2.fillPoly(mask, [points], 1)
            x, y, w, h = cv2.boundingRect(points)
            centers.append((x+w//2, y+h//2))
            labels[shape["label"]] += 1
        tiles.append((row["image"], image, mask, centers))
    return tiles, labels


def random_batch(tiles, batch_size, rng, device, crop_sampler=None):
    images, masks = [], []
    for slot in range(batch_size):
        override = crop_sampler(tiles, rng, slot) if crop_sampler is not None else None
        if override is None:
            tile_index = rng.integers(len(tiles))
        else:
            tile_index, x, y = override
        _, image, mask, centers = tiles[tile_index]
        h, w = image.shape[:2]
        if override is None:
            if centers and rng.random() < .5:
                cx, cy = centers[rng.integers(len(centers))]
                x = np.clip(cx-rng.integers(WINDOW//4, 3*WINDOW//4), 0, w-WINDOW)
                y = np.clip(cy-rng.integers(WINDOW//4, 3*WINDOW//4), 0, h-WINDOW)
            else:
                x, y = rng.integers(w-WINDOW+1), rng.integers(h-WINDOW+1)
        rgb = image[y:y+WINDOW, x:x+WINDOW]
        target = mask[y:y+WINDOW, x:x+WINDOW]
        if rng.random() < .5:
            rgb, target = rgb[:, ::-1], target[:, ::-1]
        images.append(rgb)
        masks.append(target)
    rgb = torch.from_numpy(np.stack(images)).to(device).permute(0, 3, 1, 2).float()
    scale = .85 + .3*torch.rand((batch_size, 1, 1, 1), device=device)
    delta = (torch.rand_like(scale)-.5)*20
    rgb = (rgb * scale + delta).clamp_(0, 255)
    return rgb, torch.from_numpy(np.stack(masks)).to(device).float()


@torch.inference_mode()
def validate(model, tiles, device):
    model.eval()
    per_tile = []
    for name, image, mask, _ in tiles:
        probs = np.empty(mask.shape, dtype=np.float32)
        for region, values in probability_regions(model, image, device):
            probs[region] = values
        # Counting probability intervals allows scoring all thresholds in one pass.
        indices = np.searchsorted(THRESHOLDS, probs, side="right")
        flat = indices.ravel()
        all_area = np.bincount(flat, minlength=len(THRESHOLDS)+1)
        gt_area = np.bincount(flat[mask.ravel() > 0], minlength=len(THRESHOLDS)+1)
        predicted = np.cumsum(all_area[::-1])[::-1][1:]
        tp = np.cumsum(gt_area[::-1])[::-1][1:]
        union = predicted + int(mask.sum()) - tp
        per_tile.append(dict(image=name, target=int(mask.sum()), predicted=predicted, tp=tp, union=union))
    intersections = np.stack([v["tp"] for v in per_tile])
    unions = np.stack([v["union"] for v in per_tile])
    scores = np.divide(intersections, unions, out=np.ones_like(unions, dtype=float), where=unions>0)
    chosen = int(scores.mean(axis=0).argmax())
    totals = {key: int(sum(t[key][chosen] for t in per_tile)) for key in ("predicted", "tp", "union")}
    details = [dict(image=t["image"], target_area=t["target"], predicted_area=int(t["predicted"][chosen]),
                    intersection=int(t["tp"][chosen]), iou=float(iou))
               for t, iou in zip(per_tile, scores[:, chosen])]
    return dict(threshold=float(THRESHOLDS[chosen]), mean_tile_iou=float(scores[:, chosen].mean()),
                pixel_iou=totals["tp"]/max(1, totals["union"]), mean_tile_iou_by_threshold=scores.mean(axis=0).tolist(),
                tiles=details)


DEFAULT_SAMPLING = "50% uniform native crop; 50% jittered around within-tile polygon, uniform tiles"


def main(argv=None, *, crop_sampler=None, sampling_description=DEFAULT_SAMPLING,
         split_file=None, fixed_pos_weight=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("train_logs/mural_auto_v1"))
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--architecture", choices=("unet", "segformer-b0", "deeplabv3-r18"), default="unet")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / "weights.pth"
    if checkpoint.exists():
        raise FileExistsError(f"Choose a fresh training directory to preserve {checkpoint}")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.architecture == "segformer-b0":
        from training.independent_mural_baseline import ARCHITECTURE, BinarySegFormer, PUBLISHED_SHA256, SOURCE
        model = BinarySegFormer(pretrained=True).to(device, memory_format=torch.channels_last)
        enc = list(model.network.segformer.parameters())
        dec = list(model.network.decode_head.parameters())
        model_id = ARCHITECTURE
        description = "ImageNet MiT-B0 encoder, SegFormer decoder, disease/background union"
    elif args.architecture == "deeplabv3-r18":
        from training.mural_deeplab import ARCHITECTURE, BinaryDeepLabV3
        model = BinaryDeepLabV3(pretrained=True).to(device, memory_format=torch.channels_last)
        enc = list(model.encoder.parameters())
        dec = list(model.head.parameters())
        model_id = ARCHITECTURE
        description = "ImageNet ResNet18 encoder, DeepLabV3 head, OS16, ASPP (6, 12, 18), disease/background union"
    else:
        model = MuralUNet(pretrained=True).to(device, memory_format=torch.channels_last)
        enc = [p for name, p in model.named_parameters() if name.startswith(("e1.", "e2.", "e3.", "e4.", "stem."))]
        dec = [p for name, p in model.named_parameters() if name.startswith(("d0.", "d1.", "d2.", "d3.", "head."))]
        model_id = "resnet18_unet_v1"
        description = "ResNet18 ImageNet encoder, U-Net decoder, disease/background union"
    split_file = Path(split_file or "train_logs/mural_decoder_v1/decoder/split.json")
    split = json.loads(split_file.read_bytes())
    train, train_counts = load_tiles(split, "train")
    val, val_counts = load_tiles(split, "val")
    pos_rate = sum(int(t[2].sum()) for t in train) / sum(t[2].size for t in train)
    pos_weight = model.mean.new_tensor(fixed_pos_weight if fixed_pos_weight is not None else
                                       min(5., math.sqrt((1-pos_rate)/pos_rate)))
    optimizer = torch.optim.AdamW([{"params": enc, "lr": .00012}, {"params": dec, "lr": .0008}], weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=.00002)
    report = dict(architecture=description,
                  split_sha256=digest(split_file), window=WINDOW, stride=STRIDE,
                  train_tiles=len(train), val_tiles=len(val), train_polygon_counts=dict(train_counts),
                  val_polygon_counts=dict(val_counts), train_foreground_fraction=pos_rate,
                  loss="weighted BCE + soft Dice", pos_weight=pos_weight.item(),
                  sampling=sampling_description,
                  selection="highest mean per-tile foreground IoU over east validation only",
                  thresholds=THRESHOLDS.tolist(), seed=args.seed, torch_version=torch.__version__,
                  epochs=args.epochs, steps=args.steps, batch_size=args.batch, history=[])
    if args.architecture == "segformer-b0":
        from importlib.metadata import version
        report.update(pretrained_source=SOURCE, pretrained_sha256=PUBLISHED_SHA256,
                      transformers_version=version("transformers"))
    best = -1.
    started = time.perf_counter()
    for epoch in range(1, args.epochs+1):
        model.train()
        losses = []
        for _ in range(args.steps):
            rgb, target = random_batch(train, args.batch, rng, device, crop_sampler)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type=="cuda" and torch.cuda.is_bf16_supported()):
                logits = model(rgb)
            logits = logits.float()
            prob = logits.sigmoid()
            dice = (2 * (prob*target).sum((1, 2)) + 1) / (prob.sum((1, 2)) + target.sum((1, 2)) + 1)
            loss = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight) + 1-dice.mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        scheduler.step()
        result = validate(model, val, device)
        report["history"].append(dict(epoch=epoch, loss=torch.stack(losses).mean().item(),
                                      **{k: v for k, v in result.items() if k != "tiles"}))
        print(f"epoch={epoch} mean tile IoU={result['mean_tile_iou']:.4f} pixel IoU={result['pixel_iou']:.4f} threshold={result['threshold']:.2f}", flush=True)
        if result["mean_tile_iou"] > best:
            best = result["mean_tile_iou"]
            report.update(best_epoch=epoch, validation=result)
            torch.save(dict(architecture=model_id, model_state_dict=model.state_dict(),
                            window=WINDOW, stride=STRIDE, threshold=result["threshold"], epoch=epoch),
                       checkpoint.with_suffix(".tmp"))
            checkpoint.with_suffix(".tmp").replace(checkpoint)
        progress = args.out / "progress.json"
        progress.with_suffix(".tmp").write_text(json.dumps(report, indent=2), encoding="utf8")
        progress.with_suffix(".tmp").replace(progress)
    report.update(checkpoint_sha256=digest(checkpoint), train_seconds=time.perf_counter()-started)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
