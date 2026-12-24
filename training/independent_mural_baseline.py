"""ImageNet MiT-B0 encoder with a fresh SegFormer binary segmentation head."""

import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from mural_auto_segmenter import MuralAutoSegmenter, STRIDE, WINDOW


ROOT = Path(__file__).resolve().parents[1]
PRETRAINED = ROOT / ".cache/nvidia_mit_b0_imagenet1k.bin"
SOURCE = "nvidia/mit-b0@80983a413c30d36a39c20203974ae7807835e2b4"
PUBLISHED_SHA256 = "4af8348c2a802bf76115d34797ff5ce1d9f110bb8593c22d9b66d8bd7fa227fc"
ARCHITECTURE = "segformer_b0_binary_v1"


class BinarySegFormer(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        # The local experiment uses isolated Transformers dependencies alongside
        # the existing CUDA PyTorch. Other hosts can use their normal installation.
        local_libraries = ROOT / ".cache/segformer_deps"
        if local_libraries.is_dir() and str(local_libraries) not in sys.path:
            sys.path.insert(0, str(local_libraries))
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        self.network = SegformerForSemanticSegmentation(SegformerConfig(num_labels=1))
        if pretrained:
            from training.train_mural_auto import digest
            if digest(PRETRAINED) != PUBLISHED_SHA256:
                raise ValueError("MiT-B0 pretrained weight SHA-256 differs from the pinned source")
            state = torch.load(PRETRAINED, map_location="cpu", weights_only=True)
            encoder = {k.removeprefix("segformer."): v for k,v in state.items() if k.startswith("segformer.")}
            self.network.segformer.load_state_dict(encoder, strict=True)
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, rgb):
        image = (rgb.float() / 255 - self.mean) / self.std
        logits = self.network(pixel_values=image).logits
        return F.interpolate(logits, size=rgb.shape[-2:], mode="bilinear", align_corners=False)[:, 0]


class IndependentSegmenter(MuralAutoSegmenter):
    def __init__(self, checkpoint, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.checkpoint_path = Path(checkpoint).resolve()
        state = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        if state["architecture"] != ARCHITECTURE or (state["window"], state["stride"]) != (WINDOW, STRIDE):
            raise ValueError(f"Incompatible SegFormer checkpoint: {checkpoint}")
        self.model = BinarySegFormer()
        self.model.load_state_dict(state["model_state_dict"], strict=True)
        self.model.to(self.device, memory_format=torch.channels_last).eval()
        self.threshold = float(state["threshold"])
        if not 0 < self.threshold < 1:
            raise ValueError("Invalid probability threshold")


def verify(checkpoint):
    """Replay the selected epoch at its archived threshold, checking every tile."""
    import hashlib
    import numpy as np
    from training.train_mural_auto import digest, load_tiles

    path = Path(checkpoint)
    metrics = json.loads(path.with_name("metrics.json").read_bytes())
    sha = digest(path)
    if sha != metrics["checkpoint_sha256"]:
        raise ValueError("Frozen checkpoint hash mismatch")
    segmenter = IndependentSegmenter(path)
    val_metrics = metrics["validation"]
    if segmenter.threshold != val_metrics["threshold"]:
        raise ValueError("Validation threshold mismatch")
    split = Path("train_logs/mural_decoder_v1/decoder/split.json")
    if digest(split) != metrics["split_sha256"]:
        raise ValueError("Validation split hash mismatch")
    tiles, _ = load_tiles(json.loads(split.read_bytes()), "val")
    expected = {t["image"]: t for t in val_metrics["tiles"]}
    if set(expected) != {t[0] for t in tiles} or len(expected) != len(tiles):
        raise ValueError("Validation images differ from the archived list")
    checksum = hashlib.sha256()
    for name, image, target, _ in tiles:
        native = segmenter.predict(image)
        if native.dtype != bool or native.shape != target.shape:
            raise ValueError(f"Invalid prediction type or resolution on {name}")
        r = expected[name]
        if (np.count_nonzero(native), np.count_nonzero(native & target)) != (r["predicted_area"], r["intersection"]):
            raise ValueError(f"Validation areas differ from the training record on {name}")
        checksum.update(native.tobytes())
    outcome = dict(seed=metrics["seed"], checkpoint_sha256=sha, tiles=len(tiles),
                   concatenated_masks_sha256=checksum.hexdigest(), threshold=segmenter.threshold,
                   check="strict reload; native boolean shape plus predicted and intersection areas per tile")
    path.with_name("inference_check.json").write_text(json.dumps(outcome, indent=2), encoding="utf8")
    print(path, outcome["tiles"], "validation tiles reproduced", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Verify frozen SegFormer checkpoint(s) on the east validation split.")
    parser.add_argument("checkpoints", nargs="+")
    for filename in parser.parse_args().checkpoints:
        verify(filename)
