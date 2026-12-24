"""Headless regression for one closed polygon per daily segmentation result."""

from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PIL import Image

from mural_app import SAM2MuralApp
from mural_polygon import closed_polygon, single_polygon_mask
from training.run_mural_field_review import FieldReview


def assert_polygon(points, mask, offset=(0, 0)):
    """Check the exported ring independently of the production polygonizer."""
    ring = [tuple(point) for point in points]
    assert len(ring) >= 4 and ring[0] == ring[-1]
    assert len(set(ring[:-1])) == len(ring) - 1, 'Repeated vertex in exterior ring'
    contour = np.asarray(ring, dtype=np.float32)
    assert cv2.contourArea(contour) == np.count_nonzero(mask), 'Ring area must equal foreground pixels'
    # Simple orthogonal pixel edges: non-neighbor edges cannot even touch.
    edges = [(min(x, u), min(y, v), max(x, u), max(y, v)) for (x, y), (u, v) in zip(ring, ring[1:])]
    for i, (l, t, r, b) in enumerate(edges):
        assert (l == r) != (t == b)
        for j in range(i + 2, len(edges)):
            if i == 0 and j == len(edges) - 1:
                continue
            x0, y0, x1, y1 = edges[j]
            assert max(l, x0) > min(r, x1) or max(t, y0) > min(b, y1), 'Crossing polygon edges'
    for y, x in np.ndindex(mask.shape):
        center = (offset[0] + x + .5, offset[1] + y + .5)
        inside = cv2.pointPolygonTest(contour, center, False) > 0
        assert inside == bool(mask[y, x]), (x, y, center, mask[y, x])


def example():
    raw = np.zeros((66, 90), dtype=bool)
    raw[5:19, 8:20] = True
    raw[30:61, 38:81] = True
    raw[40:50, 48:64] = False
    return raw


def check_geometry():
    raw = example()
    assert not single_polygon_mask(np.zeros_like(raw)).any()
    assert not single_polygon_mask(raw, [[1, 1]], [1]).any(), 'A missed click cannot select a remote object'
    selected = single_polygon_mask(raw, [[10, 8]], [1])
    expected = np.zeros_like(raw)
    expected[5:19, 8:20] = True
    np.testing.assert_array_equal(selected, expected)

    unprompted = single_polygon_mask(raw)
    expected[:] = False
    expected[30:61, 38:81] = True
    np.testing.assert_array_equal(unprompted, expected)
    corrected = single_polygon_mask(raw, [[42, 34], [55, 44]], [1, 0])
    assert corrected[34, 42] and not corrected[44, 55] and not corrected[8, 10]
    assert_polygon(closed_polygon(corrected), corrected)

    fixtures = [
        np.ones((1, 1), dtype=bool),
        np.ones((1, 11), dtype=bool),
        np.ones((12, 1), dtype=bool),
        np.eye(13, dtype=bool),
        np.array([[1, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=bool),
    ]
    for raw in fixtures:
        mask = single_polygon_mask(raw, [[0, 0]], [1])
        assert mask[0, 0]
        assert mask[raw].all(), 'A continuous thin crack lost originally marked pixels'
        assert_polygon(closed_polygon(mask, offset=(17, 29)), mask, (17, 29))
    # Some OpenCV releases underreport a uint8 bounding rectangle on this row.
    edge = np.zeros((6, 6), dtype=bool)
    edge[-1, :2] = True
    np.testing.assert_array_equal(single_polygon_mask(edge), edge)
    assert_polygon(closed_polygon(edge), edge)


def app_for(raw, *, frozen=False):
    """Use the actual application constructors and image methods without a desktop or weights."""
    with ExitStack() as stack:
        mock = lambda name, **kwargs: stack.enter_context(patch(name, **kwargs))
        mock('mural_app.SAM2MuralSegmenter')
        mock('mural_app.SAM2MuralApp.create_widgets')
        mock('mural_app.SAM2MuralApp.load_sam2_model')
        mock('mural_app.SAM2MuralApp._load_disease_classifier', return_value=False)
        mock('mural_app.tk.BooleanVar', side_effect=lambda value: Mock(get=Mock(return_value=value)))
        if frozen:
            for name in ('ttk.Frame', 'ttk.Button', 'ttk.Label', 'tk.StringVar'):
                mock('training.run_mural_field_review.' + name)
            app = FieldReview(Mock(), None, None, [])
        else:
            app = SAM2MuralApp(Mock(), online_learning=False)
    app.original_image = np.zeros((*raw.shape, 3), dtype=np.uint8)
    app.preview_image = app.original_image
    app.sam2_segmenter.loaded_weights_path = 'synthetic'
    app.sam2_segmenter.segment_with_points.return_value = raw
    app.sam2_segmenter.sliding_window_inference.return_value = raw
    app.auto_segmenter = Mock()
    app.auto_segmenter.predict.return_value = raw
    app.status_var = Mock()
    app.auto_segment_button = Mock()
    app.auto_status_var = Mock()
    app.canvas = Mock()
    app.update_info = Mock()
    app.display_image = Mock()
    app._refresh_review = Mock()
    app._compute_visible_original_region = lambda: (0, 0, raw.shape[1], raw.shape[0])
    app._run_image_job = lambda work, finish, failed=None, progress=None: finish(work(lambda *_: None))
    app.predict_or_choose_disease_type = Mock(return_value=('裂隙', ''))
    app._classify_component = Mock(return_value=('裂隙', 1.0))
    return app


def check_application():
    raw = example()
    expected = single_polygon_mask(raw, [[10, 8]], [1])
    for sliding in (False, True):
        app = app_for(raw)
        assert app.single_polygon_results
        app.current_points, app.current_labels = [[10, 8]], [1]
        if sliding:
            app.sam2_sliding_window_segment()
            np.testing.assert_array_equal(app.global_mask_full, expected)
        else:
            app.sam2_segment()
            np.testing.assert_array_equal(app.current_mask_full, expected)
        app.save_current_segmentation()
        result, = app.saved_results
        assert result.area_pixels == expected.sum()
        with (tempfile.TemporaryDirectory() as folder,
              patch('mural_app.filedialog.askdirectory', return_value=folder),
              patch('mural_app.messagebox.showinfo')):
            app.save_all_results()
            out = Path(folder)
            records = json.loads((out / '分割信息.json').read_text(encoding='utf8'))['results']
            record, = records
            assert record['area_pixels'] == expected.sum()
            assert_polygon(record['polygon'], expected)
            with Image.open(out / '所有病害掩膜_combined.png') as im:
                np.testing.assert_array_equal(np.asarray(im) != 0, expected)

    app = app_for(raw)
    app.start_automatic_segmentation()
    assert len(app.pending_candidates) == 2
    for candidate in app.pending_candidates:
        y, x, _, _ = candidate.bbox
        assert_polygon(candidate.to_dict()['polygon'], candidate.mask, (x, y))
    assert app.pending_preview[44, 55], 'Automatic preview must show the same filled geometry as save'
    frozen = app_for(raw, frozen=True)
    assert not frozen.single_polygon_results
    frozen.start_automatic_segmentation()
    assert len(frozen.pending_candidates) == 2
    np.testing.assert_array_equal(frozen.pending_preview, raw)
    assert sum(c.area_pixels for c in frozen.pending_candidates) == raw.sum()

    nested = raw.copy()
    nested[45, 55] = True
    app = app_for(nested)
    app.start_automatic_segmentation()
    assert len(app.pending_candidates) == 3
    app._remove_pending(max(app.pending_candidates, key=lambda candidate: candidate.area_pixels))
    assert app.pending_preview[45, 55] and not app.pending_preview[44, 55]

    for kind in ('polygon', 'polyline'):
        app = app_for(raw)
        app.is_manual_mode = True
        app.manual_mode_type = kind
        app.manual_points = [[10, 10], [23, 23], [10, 23], [23, 10]]
        app.finish_manual_shape()
        mask = app.current_mask_full.copy()
        app.save_current_segmentation()
        result, = app.saved_results
        assert result.source == 'manual'
        assert_polygon(result.to_dict()['polygon'], mask)


if __name__ == '__main__':
    check_geometry()
    check_application()
    print('Verified single-polygon geometry, point and sliding saves, JSON/PNG export, automatic candidates and frozen review.')
