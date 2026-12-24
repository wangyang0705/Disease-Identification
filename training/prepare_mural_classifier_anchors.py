"""Package frozen, training-only reference features for online disease classification."""

import hashlib
import json
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

import numpy as np
import torch
from torchvision import models

from mural_classifier_adaptation import ALGORITHM_VERSION, ANCHOR_DIR
from mural_classifier_memory import hash_checkpoint
from training.train_east_classifier import CLASS_NAMES, load_patches, prepare


SPLIT = Path('train_logs/mural_decoder_v1/decoder/split.json')
WEIGHTS = (Path('train_logs/east_classifier_v1/disease_classifier.pth'), Path('checkpoints/disease_classifier.pth'))
PER_CLASS = 32


def _rank(identifier):
    return hashlib.sha256(str(identifier).encode()).digest()


def choose_anchors(ids, names, guesses):
    selected = []
    for label in names:
        by_image = defaultdict(list)
        for i, (path, shape, category) in enumerate(ids):
            if CLASS_NAMES[category] == label == guesses[i]:
                by_image[path].append(i)
        # Round-robin across tiles before sampling a second region from a tile.
        tiles = sorted(by_image, key=_rank)
        groups = [sorted(by_image[path], key=lambda i: _rank(ids[i])) for path in tiles]
        sequence = (i for layer in zip_longest(*groups) for i in layer if i is not None)
        selected.extend(list(sequence)[:PER_CLASS])
    return selected


@torch.inference_mode()
def package(path, pixels, ids):
    state = torch.load(path, weights_only=True, map_location='cpu')
    checkpoint = hash_checkpoint(path)
    names = sorted(state['class_to_idx'], key=state['class_to_idx'].get)
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(names))
    model.load_state_dict(state['model_state_dict'])
    model.eval()
    trunk = torch.nn.Sequential(*list(model.children())[:-1])
    vectors = torch.cat([trunk(prepare(batch, False)).flatten(1) for batch in pixels.split(32)])
    guesses = [names[i] for i in model.fc(vectors).argmax(1).tolist()]
    features = torch.nn.functional.normalize(vectors, dim=1).numpy()
    selected = choose_anchors(ids, names, guesses)
    eligible = [i for i, (_, _, label) in enumerate(ids) if CLASS_NAMES[label] in names]
    center = features[eligible].mean(axis=0, dtype=np.float64).astype(np.float32)
    ANCHOR_DIR.mkdir(parents=True, exist_ok=True)
    out = ANCHOR_DIR / f'{checkpoint}.npz'
    np.savez_compressed(out, version=ALGORITHM_VERSION, checkpoint=checkpoint, classes=names, center=center,
                        anchors=features[selected], anchor_ids=[ids[i] for i in selected],
                        training_split_sha256=hash_checkpoint(SPLIT), training_instances=len(eligible))
    print(f'{path}: {len(eligible)} training regions, {len(selected)} replay anchors, '
          f'{[sum(guesses[i] == label for i in selected) for label in names]} per class')


def main():
    torch.set_num_threads(4)
    rows = json.loads(SPLIT.read_bytes())
    pixels, _, ids = load_patches(rows, 'train', 'cpu')
    for path in WEIGHTS:
        package(path, pixels, ids)


if __name__ == '__main__':
    main()
