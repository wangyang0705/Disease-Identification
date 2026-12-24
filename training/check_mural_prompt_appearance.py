"""Deterministic remote-content checks through both SAM GUI inference entry points."""

import numpy as np
import torch
from torch.nn import functional as F

from sam2_segmenter import SAM2MuralSegmenter


class ClickedObjectPredictor:
    """A decoder deliberately limited to the island touching the positive click."""

    mask_threshold = 0.0

    def set_image(self, image):
        self.image = image

    def get_image_embedding(self):
        image = torch.from_numpy(self.image.copy()).permute(2, 0, 1).float()[None]
        return F.adaptive_avg_pool2d(image, (16, 16))

    def predict(self, point_coords, point_labels, **kwargs):
        import cv2
        mask = np.zeros(self.image.shape[:2], dtype=bool)
        for (px, py), label in zip(point_coords, point_labels):
            if label != 1:
                continue
            x, y = round(px), round(py)
            color = (self.image == self.image[y, x]).all(axis=-1)
            _, regions = cv2.connectedComponents(color.astype(np.uint8), connectivity=8)
            mask |= regions == regions[y, x]
        if kwargs.get("return_logits", False):
            return np.where(mask, 4., -4.)[None], np.ones(1), None
        return mask[None], np.ones(1), None


def main():
    model = SAM2MuralSegmenter()
    model.is_loaded = True
    model.predictor = ClickedObjectPredictor()
    image = np.full((128, 360, 3), [165, 138, 104], np.uint8)
    for left in [24, 258]:
        image[30:77, left:left+32] = [83, 51, 39]
    # Two visually similar marks, one entirely outside the existing outline.
    for left in [85, 196]:
        image[30:77, left:left+30] = [166, 97, 105]
    # Same mean pigment as the positive but a visibly different stripe texture.
    image[83:119, 155:189] = [83, 51, 39]
    image[83:119:2, 155:189] += 20
    image[84:119:2, 155:189] -= 20

    def segment(points, labels, **kwargs):
        return model.segment_with_points(image, points, labels, match_appearance=True, **kwargs)

    first = segment([[40, 56]], [1])
    assert first[56, 273] and not first[56, 99] and not first[104, 171]
    prior = first.copy()
    prior[34:72, 199:222] = True
    corrected = segment([[40, 56], [99, 56]], [1, 0], previous_mask=prior)
    assert not prior[56, 99] and corrected[56, 273] and not corrected[56, 210]
    assert not (corrected & ~prior).any()
    prior[34:72, 89:111] = True
    corrected = segment([[40, 56], [99, 56]], [1, 0], previous_mask=prior)
    assert not corrected[56, 99] and not corrected[56, 210] and corrected[56, 273]

    prior = np.zeros_like(first)
    prior[30:77, 24:56] = True
    grown = segment([[40, 56], [99, 56]], [1, 0], previous_mask=prior, expand_from_positive=True)
    assert grown[56, 273] and not grown[56, 99]

    # Opposite labels at one native pixel obey the last edit.
    switched = segment([[40, 56], [99, 56], [99, 56]], [1, 1, 0])
    assert not switched[56, 99] and not switched[56, 210]
    tiled = model.sliding_window_inference(image, [[40, 56], [99, 56]], [1, 0],
                                           window_size=128, stride=80, match_appearance=True)
    assert tiled[56, 273] and not tiled[56, 210] and not tiled[104, 171]

    print("Verified distant positive and negative transfer, texture discrimination, prior expansion, "
          "conflicting clicks, and exemplar transfer to unclicked sliding windows.")


if __name__ == "__main__":
    main()
