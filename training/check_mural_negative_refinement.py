"""Focused regression checks for background-click decoding without GPU weights."""

import cv2
import numpy as np
import torch

from mural_negative_refinement import effective_clicks, refine_negative_mask, refine_negative_on_image
from sam2_segmenter import SAM2MuralSegmenter


class Predictor:
    mask_threshold = 0.

    def __init__(self, logits):
        self.logits = logits
        self.image_shape = logits.shape
        self.embeddings = 0
        self.calls = []
        self.model = torch.nn.Linear(1, 1)

    def set_image(self, image):
        self.image_shape = image.shape[:2]
        self.embeddings += 1

    def predict(self, *, point_coords, point_labels, mask_input, multimask_output, return_logits):
        assert return_logits
        if mask_input is not None:
            assert mask_input.shape == (1, 256, 256) and mask_input.dtype == np.float32
        self.calls.append((multimask_output, mask_input is not None))
        h, w = self.image_shape
        output = cv2.resize(self.logits, (w, h), interpolation=cv2.INTER_NEAREST)
        return output[None], np.array([.9]), None


def main():
    h, w = 80, 120
    image = np.zeros((h, w, 3), np.uint8)
    prior = np.zeros((h, w), bool)
    prior[10:65, 10:98] = True
    sam = prior.copy()
    sam[15:36, 61:98] = False
    sam[50:65, 10:35] = False
    positive, negative = (25, 25), (80, 23)
    points, labels = effective_clicks([positive, negative, positive], [0, 0, 1], (h, w))
    assert list(labels) == [0, 1]
    predictor = Predictor(2. * sam.astype(np.float32) - 1.)
    corrected = refine_negative_on_image(predictor, image, points, labels, prior)
    expected = prior.copy()
    expected[15:36, 61:98] = False
    assert np.array_equal(corrected, expected) and predictor.embeddings == 1
    assert predictor.calls == [(False, False), (False, True)]
    outside = refine_negative_on_image(predictor, image, np.array([positive, (1, 1)]), np.array([1, 0]), corrected)
    assert np.array_equal(outside, corrected) and predictor.embeddings == 1

    # Even if every SAM candidate includes the erroneous patch, the local logit
    # exclusion affects a region and leaves nearby definite foreground and distant pixels intact.
    ignores_negative = Predictor(2. * prior.astype(np.float32) - 1.)
    corrected = refine_negative_mask(ignores_negative, points, labels, prior.shape, prior)
    assert not corrected[negative[1], negative[0]] and corrected[positive[1], positive[0]]
    assert 1 < np.count_nonzero(prior ^ corrected) < 50 and ignores_negative.calls[-1] == (True, False)

    # A large disconnected background blob must not replace either positive-supported component.
    components = np.zeros_like(prior)
    components[45:, 50:] = True
    components[4:9, 4:9] = True
    components[14:21, 24:31] = True
    result = refine_negative_mask(Predictor(2. * components.astype(np.float32) - 1.),
                                  [(6, 6), (27, 16), (80, 60)], [1, 1, 0], prior.shape)
    assert result.sum() == 25 + 49 and not result[60, 80]
    # Full orthophoto processing must bound memory and preserve fine untouched geometry on enlargement.
    full = np.ones((1600, 3000), dtype=bool)
    full[100, 150] = False
    large_predictor = Predictor(np.ones((32, 32), np.float32))
    large = refine_negative_on_image(large_predictor, np.zeros((*full.shape, 3), np.uint8),
                                     np.array([[30, 400], [2000, 900]]), np.array([1, 0]), full)
    assert max(large_predictor.image_shape) <= 2048 and large.shape == full.shape
    assert not large[100, 150] and large[400, 30] and not large[900, 2000]

    # The opposing clicks can round to a common decoder pixel on a large view.
    line = np.zeros_like(full)
    line[901, 4:2997] = True
    line_test = refine_negative_on_image(large_predictor, np.zeros((*line.shape, 3), np.uint8),
                                         np.array([[2000, 901], [2001, 901]]), np.array([1, 0]), line)
    assert line_test[901, 2000] and not line_test[901, 2001] and not (line_test & ~line).any()

    # Other tiles must not put the negative pixel back when overlapping outputs are unioned.
    segmenter = SAM2MuralSegmenter()
    segmenter.is_loaded = True
    segmenter.predictor = Predictor(np.ones((32, 32), np.float32))
    windows = segmenter.sliding_window_inference(np.zeros((512, 800, 3), np.uint8),
               [[200, 240], [575, 240], [510, 242]], [1, 1, 0], window_size=512, stride=256,
               prompt_driven=False, refine_negatives=True)
    assert windows[240, 200] and windows[240, 575] and not windows[242, 510]
    print('Verified iterative prompts, component support, negative-only stability, orthophotos and tile overlap.')


if __name__ == '__main__':
    main()
