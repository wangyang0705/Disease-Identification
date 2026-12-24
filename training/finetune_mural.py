"""Train and compare SAM 2.1-L point-prompted mural instance segmenters."""

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf8")
    temp.replace(path)


def wall_split(x, y, w, h):
    # Coordinates of disjoint regions on 140110-0045-JZ01-BH01, with guard strips.
    if x >= 2024 and x+w <= 4130:
        return "val"
    if x >= 9700 or (x+w <= 1600 and y+h <= 8768):
        return "test"
    if (x+w <= 2008 or x >= 4146) and x+w <= 9684 and (x >= 1616 or y >= 8784):
        return "train"
    return "buffer"


class Instance:
    def __init__(self, tile, name, polygons, w, h):
        self.tile, self.name = tile, name
        self.size = (h, w)
        points = np.concatenate(polygons)
        lo = np.clip(points.min(0), (0, 0), (w-1, h-1))
        hi = np.clip(points.max(0), (0, 0), (w-1, h-1))
        self.x, self.y = map(int, lo)
        self.mask = np.zeros((int(hi[1]-lo[1]+1), int(hi[0]-lo[0]+1)), np.uint8)
        for polygon in polygons:
            cv2.fillPoly(self.mask, [polygon-lo], 1)
        yy, xx = np.where(self.mask)
        if not len(xx):
            raise ValueError(f"Empty annotation in {tile}")
        dist = cv2.distanceTransform(np.pad(self.mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        cy, cx = np.unravel_index(dist.argmax(), dist.shape)
        far = np.argmax((xx-cx)**2 + (yy-cy)**2)
        self.positives = [(int(cx+self.x), int(cy+self.y)), (int(xx[far]+self.x), int(yy[far]+self.y))]
        # Nearby exterior point inside the image, selected independently of the model.
        extended = np.pad(self.mask, 8)
        band = cv2.dilate(extended, np.ones((15, 15), np.uint8)) - extended
        by, bx = np.where(band)
        by, bx = by+self.y-8, bx+self.x-8
        valid = (by >= 0) & (bx >= 0) & (by < h) & (bx < w)
        self.negative = None
        if valid.any():
            by, bx = by[valid], bx[valid]
            i = len(by)//2
            self.negative = (int(bx[i]), int(by[i]))

    def tensors(self, clicks, augment):
        h, w = self.size
        mask = np.zeros((h, w), np.uint8)
        mh, mw = self.mask.shape
        mask[self.y:self.y+mh, self.x:self.x+mw] = self.mask
        points = self.positives.copy()
        if augment and random.random() < .6:
            ys, xs = np.where(self.mask)
            i = random.randrange(len(xs))
            points[0] = (int(xs[i]+self.x), int(ys[i]+self.y))
        labels = [1, 1]
        if clicks == 3:
            points.append(self.negative or points[0])
            labels.append(0 if self.negative is not None else 1)
        return mask, points[:clicks], labels[:clicks]


def dataset(sources):
    splits = defaultdict(list)
    manifest = []
    for row in json.loads(sources.read_text(encoding="utf8")):
        hits = [hit for hit in row["matches"] if Path(hit["source"]).name.startswith("140110-0045-JZ01-BH01")]
        if len(hits) != 1:
            raise ValueError(f"Missing unique east-wall registration: {row['image']}")
        ann = json.loads(Path(row["annotation"]).read_bytes())
        w, h = ann["imageWidth"], ann["imageHeight"]
        xy = hits[0]["xy"]
        split = wall_split(*xy, w, h)
        manifest.append(dict(image=row["image"], annotation=row["annotation"], xy=xy, split=split))
        if split == "buffer":
            continue
        groups = defaultdict(list)
        for i, shape in enumerate(ann["shapes"]):
            if shape["shape_type"] != "polygon":
                raise ValueError(f"Unsupported shape in {row['annotation']}")
            group = shape.get("group_id")
            key = (shape["label"], ("polygon", i) if group is None else ("group", group))
            groups[key].append(np.rint(shape["points"]).astype(np.int32))
        for (label, _), polygons in groups.items():
            splits[split].append(Instance(row["image"], label, polygons, w, h))
    return splits, manifest


class LowRankQKV(nn.Module):
    def __init__(self, base, rank=8):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.up = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.up.weight)
        self.scale = 2.0

    def forward(self, x):
        return self.base(x) + self.up(self.down(x)) * self.scale


class Experiment:
    def __init__(self, mode):
        self.model = build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", "checkpoints/sam2.1_hiera_l.pt")
        self.model.requires_grad_(False)
        self.predictor = SAM2ImagePredictor(self.model)
        self.decoder = self.model.sam_mask_decoder
        self.decoder.requires_grad_(True)
        for layer in (self.decoder.conv_s0, self.decoder.conv_s1):
            layer.requires_grad_(False)
        self.adapters = []
        if mode == "lora":
            for idx in [41, 42, 43]:
                attention = self.model.image_encoder.trunk.blocks[idx].attn
                attention.qkv = LowRankQKV(attention.qkv)
                self.adapters.append(attention)
        self.cache = {}
        self.params = {n: p for n, p in self.model.named_parameters() if p.requires_grad}

    def features(self, tile):
        if tile in self.cache:
            return self.cache[tile]
        rgb = cv2.cvtColor(cv2.imread(tile), cv2.COLOR_BGR2RGB)
        if self.adapters:
            pred = self.predictor
            inputs = pred._transforms(rgb)[None].cuda()
            output = self.model.forward_image(inputs)
            _, feats, _, _ = self.model._prepare_backbone_features(output)
            if self.model.directly_add_no_mem_embed:
                feats[-1] = feats[-1] + self.model.no_mem_embed
            levels = [f.permute(1, 2, 0).reshape(1, -1, *size) for f, size in zip(feats, pred._bb_feat_sizes)]
            return levels[-1], levels[:-1]
        self.predictor.set_image(rgb)
        feats = self.predictor._features
        result = feats["image_embed"], feats["high_res_feats"]
        self.cache[tile] = result
        return result

    def forward(self, samples, clicks, augment, features):
        target, coords, labels = zip(*(s.tensors(clicks, augment) for s in samples))
        hw = samples[0].size
        target = torch.from_numpy(np.stack(target)).cuda().float()
        coords = torch.tensor(coords, dtype=torch.float32, device="cuda")
        coords = self.predictor._transforms.transform_coords(coords, normalize=True, orig_hw=hw)
        labels = torch.tensor(labels, dtype=torch.int32, device="cuda")
        sparse, dense = self.model.sam_prompt_encoder((coords, labels), None, None)
        logits, scores, _, _ = self.decoder(
            image_embeddings=features[0], image_pe=self.model.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense, multimask_output=False,
            repeat_image=len(samples) > 1, high_res_features=features[1])
        logits = self.predictor._transforms.postprocess_masks(logits, hw)[:, 0]
        binary = logits.detach() > 0
        inter = (binary * target).sum((1, 2))
        iou = inter / (binary.sum((1, 2)) + target.sum((1, 2))-inter).clamp_min(1)
        prob = logits.sigmoid()
        dice = (2*(prob*target).sum((1, 2))+1) / (prob.sum((1, 2))+target.sum((1, 2))+1)
        loss = F.binary_cross_entropy_with_logits(logits, target) + 1-dice.mean() + .05*F.l1_loss(scores[:, 0], iou)
        return loss, iou

    def snapshot(self):
        return {name: p.detach().cpu().clone() for name, p in self.params.items()}

    def restore(self, state):
        with torch.no_grad():
            for name, p in self.params.items():
                p.copy_(state[name])

    def export(self, output):
        for attention in self.adapters:
            adapter = attention.qkv
            with torch.no_grad():
                adapter.base.weight.add_(adapter.up.weight @ adapter.down.weight, alpha=adapter.scale)
            attention.qkv = adapter.base
        temp = output.with_suffix(".tmp")
        torch.save(self.model.state_dict(), temp)
        temp.replace(output)


@torch.no_grad()
def evaluate(exp, samples):
    exp.decoder.eval()
    by_tile = defaultdict(list)
    for sample in samples:
        by_tile[sample.tile].append(sample)
    values = {1: defaultdict(list), 3: defaultdict(list)}
    for tile, group in by_tile.items():
        features = exp.features(tile)
        for start in range(0, len(group), 6):
            batch = group[start:start+6]
            for clicks in values:
                _, ious = exp.forward(batch, clicks, False, features)
                for sample, score in zip(batch, ious.tolist()):
                    values[clicks][sample.name].append(score)
    result = {}
    for clicks, by_label in values.items():
        means = {k: float(np.mean(v)) for k, v in by_label.items()}
        result[str(clicks)] = dict(per_class=means, macro=float(np.mean(list(means.values()))),
                                   counts={k: len(v) for k, v in by_label.items()})
    result["selection_score"] = (result["1"]["macro"] + result["3"]["macro"])/2
    return result


def step(exp, optimizer, batch, clicks, augment):
    exp.decoder.train()
    optimizer.zero_grad(set_to_none=True)
    loss, _ = exp.forward(batch, clicks, augment, exp.features(batch[0].tile))
    loss.backward()
    norm = nn.utils.clip_grad_norm_(list(exp.params.values()), 1.0, error_if_nonfinite=True)
    if norm.item() <= 0:
        raise RuntimeError("Decoder gradient vanished")
    if exp.adapters and not all(a.qkv.up.weight.grad is not None for a in exp.adapters):
        raise RuntimeError("Encoder adapter disconnected")
    optimizer.step()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=["decoder", "lora"], default="decoder")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=120)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out/"metrics.json").exists():
        raise ValueError("Choose a fresh experiment directory")
    torch.manual_seed(42)
    random.seed(42)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("high")
    splits, manifest = dataset(args.sources)
    write_json(args.out/"split.json", manifest)
    train = splits["train"]
    exp = Experiment(args.mode)
    init = exp.snapshot()
    report = dict(mode=args.mode, seed=42, epochs=args.epochs, steps_per_epoch=args.steps,
                  torch=torch.__version__, gpu=torch.cuda.get_device_name(), trainable=sum(p.numel() for p in exp.params.values()),
                  counts={k: dict(Counter(s.name for s in v)) for k, v in splits.items()})
    by_tile = defaultdict(list)
    for s in train:
        by_tile[s.tile].append(s)
    smoke = random.sample(train, 8)
    opt = torch.optim.AdamW(exp.params.values(), lr=1e-4)
    report["smoke_before"] = evaluate(exp, smoke)
    for _ in range(6):
        for s in smoke:
            step(exp, opt, [s], 1, False)
    report["smoke_after"] = evaluate(exp, smoke)
    print("8-instance smoke IoU@1:", report["smoke_before"]["1"]["macro"], report["smoke_after"]["1"]["macro"], flush=True)
    if report["smoke_after"]["1"]["macro"] <= report["smoke_before"]["1"]["macro"]:
        raise RuntimeError("Miniature training did not improve the fixed-instance check")
    exp.restore(init)
    del init, opt
    report["baseline_val"] = evaluate(exp, splits["val"])
    print("Baseline validation", report["baseline_val"]["selection_score"], flush=True)
    opt = torch.optim.AdamW(exp.params.values(), lr=1e-4, weight_decay=1e-4)
    best = -math.inf
    report["history"] = []
    labels = Counter(s.name for s in train)
    weights = [1/math.sqrt(labels[s.name]) for s in train]
    for epoch in range(1, args.epochs+1):
        for anchor in random.choices(train, weights=weights, k=args.steps):
            others = [s for s in by_tile[anchor.tile] if s is not anchor]
            batch = [anchor] + random.sample(others, min(3, len(others)))
            step(exp, opt, batch, random.choice((1, 3)), True)
        val = evaluate(exp, splits["val"])
        report["history"].append(val)
        print("Epoch", epoch, "validation", val["1"]["macro"], val["3"]["macro"], flush=True)
        if val["selection_score"] > best:
            best = val["selection_score"]
            best_state = exp.snapshot()
            report["best_epoch"] = epoch
        write_json(args.out/"progress.json", report)
    exp.restore(best_state)
    exp.export(args.out/"weights.pth")
    write_json(args.out/"metrics.json", report)


if __name__ == "__main__":
    main()
