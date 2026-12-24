"""Exercise Ctrl+click and mask refinement through the real Windows Tk controls."""

import argparse
import tempfile
from pathlib import Path
from tkinter import ttk
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from mural_polygon import single_polygon_mask
from training.check_mural_online_feedback_gui import daily_gui, descendants, pending, select


def click_pixel(app, point, *, background=False):
    left, top = app.calculate_display_position()
    scale = app.scale_factor * app.display_scale
    x, y = point
    screen_x, screen_y = int(round(left + x * scale)), int(round(top + y * scale))
    assert 0 <= screen_x < app.canvas.winfo_width() and 0 <= screen_y < app.canvas.winfo_height()
    sequence = '<Control-ButtonPress-1>' if background else '<ButtonPress-1>'
    app.canvas.event_generate(sequence, x=screen_x, y=screen_y)
    app.canvas.event_generate('<ButtonRelease-1>', x=screen_x, y=screen_y)
    app.root.update()


def verify(root, source, rgb):
    with daily_gui(root) as app:
        # A mapped widget is required for Tk to dispatch its actual mouse bindings.
        # Keep the test window invisible to the desktop user while exercising Tk.
        window = app.root.winfo_toplevel()
        window.attributes('-alpha', 0)
        window.geometry('930x650')
        window.deiconify()
        window.update()
        app.max_preview_side = 480
        app.open_image(str(source))
        assert app.display_scale == .5
        controls = {w.cget('text'): w for w in descendants(app.root) if isinstance(w, ttk.Button)}
        cx, cy = rgb.shape[1] // 2, rgb.shape[0] // 2
        positive = [cx, cy]
        negative = [cx + 12, cy + 4]
        prior = np.zeros(rgb.shape[:2], dtype=bool)
        prior[cy-30:cy+31, cx-30:cx+41] = True
        refined = prior.copy()
        refined[:, cx+9:] = False
        inputs = []

        def infer(crop, points, labels, progress_callback=None, *, match_appearance=False,
                  expand_from_positive=None, previous_mask=None):
            # All production local crops are views of the full RGB. Derive the origin from the view.
            assert np.shares_memory(crop, app.original_image)
            pos = crop.ctypes.data - app.original_image.ctypes.data
            y, col = divmod(pos, app.original_image.strides[0])
            x = col // app.original_image.strides[1]
            geometry = np.s_[y:y+crop.shape[0], x:x+crop.shape[1]]
            full_points = [(p[0]+x, p[1]+y) for p in points]
            inputs.append((full_points, list(labels), match_appearance, previous_mask, expand_from_positive))
            if previous_mask is not None:
                assert np.array_equal(previous_mask, prior[geometry]), 'Prior mask is in the wrong coordinate system'
            return (refined if 0 in labels else prior)[geometry].copy()

        with (patch.object(app.sam2_segmenter, 'is_loaded', True),
              patch.object(app.sam2_segmenter, 'segment_with_points', side_effect=infer),
              patch('mural_app.messagebox.showwarning') as warning,
              patch('mural_app.messagebox.showinfo'),
              patch('mural_app.messagebox.showerror') as error):
            app.scale_factor = 1.
            app.display_image()
            click_pixel(app, positive)
            assert app.current_points == [positive] and app.current_labels == [1]
            controls['运行 SAM 2 点提示分割'].invoke()
            assert np.array_equal(app.current_mask_full, prior)
            assert inputs[-1][2:] == (True, None, True)
            with patch('mural_app.messagebox.askyesno', return_value=True):
                controls['清除当前分割结果'].invoke()
            assert app.current_mask_full is None and app.current_points == [positive]
            controls['运行 SAM 2 点提示分割'].invoke()
            assert inputs[-1][2:] == (True, None, True)

            # A second example INSIDE an already selected mask must still initiate a search for
            # similar foreground elsewhere. Its old contour remains available in the same coordinates.
            other_positive = [cx-10, cy]
            click_pixel(app, other_positive)
            controls['运行 SAM 2 点提示分割'].invoke()
            assert inputs[-1][3] is not None and inputs[-1][4] is True
            assert np.array_equal(app.current_mask_full, prior)

            app.scale_factor = 4.
            app.display_image()
            count = len(inputs)
            controls['运行 SAM 2 点提示分割'].invoke()
            assert len(inputs) == count + 1 and inputs[-1][3] is not None and inputs[-1][4] is True
            controls['运行 SAM 2 点提示分割'].invoke()
            assert len(inputs) == count + 1
            app.canvas.event_generate('<ButtonPress-3>', x=110, y=96)
            app.canvas.event_generate('<B3-Motion>', x=135, y=82)
            app.canvas.event_generate('<ButtonRelease-3>', x=135, y=82)
            app.root.update()
            assert (app.pan_offset_x, app.pan_offset_y) == (25, -14)
            click_pixel(app, negative, background=True)
            assert app.current_points == [positive, other_positive, negative] and app.current_labels == [1, 1, 0]
            assert app.canvas.itemcget(app.point_items[-1], 'fill') == 'red'
            click_pixel(app, negative, background=True)
            assert app.current_points == [positive, other_positive, negative] and app.current_labels == [1, 1, 0]
            controls['保存当前分割'].invoke()
            assert not app.saved_results, 'An old contour must not be saved with unprocessed prompts'
            controls['运行 SAM 2 点提示分割'].invoke()
            points, labels, enabled, before, expand = inputs[-1]
            assert points == [tuple(positive), tuple(other_positive), tuple(negative)] and labels == [1, 1, 0]
            assert enabled and before is not None and expand is False
            assert np.array_equal(app.current_mask_full, refined)
            controls['保存当前分割'].invoke()
            saved, = app.saved_results
            assert saved.points == [positive, other_positive, negative] and saved.labels == [1, 1, 0]
            select(app, saved)
            controls['用点提示修正选中轮廓'].invoke()
            assert app.current_points == saved.points and app.current_labels == saved.labels
            assert app.applied_positive_points == {tuple(positive), tuple(other_positive)}

            # Correct an existing automatic candidate that has no saved human foreground clicks.
            candidate = pending(app, prior)
            app.pending_preview = prior[::2, ::2].copy()
            app.rebuild_base_display_image()
            app.active_result_index = 0
            controls['用点提示修正选中轮廓'].invoke()
            removed = ((cy-10)//2, (cx+24)//2)
            kept = ((cy-10)//2, (cx-10)//2)
            original = app.preview_image
            assert not np.array_equal(app.base_display_image[removed], original[removed])  # Orange candidate.
            assert not np.array_equal(app.create_display_image()[removed], app.base_display_image[removed])  # Selected.
            click_pixel(app, negative, background=True)
            count = len(inputs)
            controls['运行 SAM 2 点提示分割'].invoke()
            assert len(inputs) == count + 1 and inputs[-1][3] is not None
            points, labels, enabled, _, expand = inputs[-1]
            assert enabled and expand is False and (tuple(negative), 0) in zip(points, labels)
            assert np.array_equal(app.current_mask_full, refined)
            preview = app.create_display_image()
            assert np.array_equal(preview[removed], original[removed]), 'Previous candidate obscures the correction'
            assert not np.array_equal(preview[kept], original[kept]), 'Revised foreground should stay visible'
            controls['保存当前分割'].invoke()
            assert app.saved_results[-1].candidate_id == candidate.candidate_id
            assert app.saved_results[-1].source == 'sam2_corrected' and not app.pending_candidates
            assert app.saved_results[-1].points == [negative] and app.saved_results[-1].labels == [0]

            # Put a previous positive point outside the new viewport, then refine at its edge.
            app.start_new_region()
            click_pixel(app, positive)
            controls['运行 SAM 2 点提示分割'].invoke()
            x0, y0 = app.calculate_display_position()
            display_x = x0 + int(cx * app.display_scale * app.scale_factor)
            app.pan_offset_x += -display_x - 2
            app.display_image()
            ox, _, _, _ = app._compute_visible_original_region()
            assert cx < ox <= negative[0]
            click_pixel(app, negative, background=True)
            count = len(inputs)
            controls['运行 SAM 2 点提示分割'].invoke()
            assert len(inputs) == count + 1
            assert inputs[-1][0] == [tuple(positive), tuple(negative)] and inputs[-1][3] is not None
            assert np.array_equal(app.current_mask_full, refined)

            # A freshly opened image has no target or prior. A background click alone is insufficient.
            app.open_image(str(source))
            click_pixel(app, negative, background=True)
            warning.reset_mock()
            count = len(inputs)
            controls['运行 SAM 2 点提示分割'].invoke()
            assert len(inputs) == count and warning.called
            click_pixel(app, negative)
            assert app.current_points == [negative] and app.current_labels == [1]
            app.start_new_region()
            click_pixel(app, positive)
            click_pixel(app, negative, background=True)
            with patch.object(app.sam2_segmenter, 'sliding_window_inference', return_value=refined) as slide:
                controls['带点全图滑窗分割'].invoke()
                slide.assert_called_once()
                assert slide.call_args.kwargs['global_points'] == [positive, negative]
                assert slide.call_args.kwargs['global_labels'] == [1, 0]
                assert slide.call_args.kwargs.get('match_appearance')
                assert np.array_equal(app.global_mask_full, refined)
            toggle = next(w for w in descendants(app.root) if isinstance(w, ttk.Checkbutton)
                          and w.cget('text') == '匹配相似区域')
            toggle.invoke()
            assert not app.match_appearance.get() and app.global_mask_full is None
            assert app.current_points == [positive, negative]
            with patch.object(app.sam2_segmenter, 'segment_with_points', return_value=refined) as single:
                controls['运行 SAM 2 点提示分割'].invoke()
                assert single.call_args.kwargs.get('refine_negatives')
                assert not single.call_args.kwargs.get('match_appearance')
            toggle.invoke()
            assert app.match_appearance.get() and app.current_mask_full is None
            error.assert_not_called()
            assert app.auto_segmenter is None


@torch.inference_mode()
def verify_deployed(root):
    import cv2
    from training.evaluate_mural_negative_clicks import error_point
    from training.evaluate_mural_repeated_content import selected_crops

    _, crop, target, positive = next(selected_crops())
    image = np.concatenate([crop, crop], axis=1)
    source = root / "two_mural_patches.png"
    Image.fromarray(image).save(source)
    ring = cv2.dilate(target.view(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & ~target
    negative = error_point(ring)
    assert negative is not None
    with daily_gui(root) as app:
        window = app.root.winfo_toplevel()
        window.attributes('-alpha', 0)
        window.geometry('1280x740')
        window.deiconify()
        window.update()
        assert app.sam2_segmenter.load_model()
        app.open_image(str(source))
        app.scale_factor = 1.
        app.display_image()
        assert app._compute_visible_original_region() == (0, 0, image.shape[1], image.shape[0])
        assert app.auto_segmenter is None
        run_button = next(w for w in descendants(app.root) if isinstance(w, ttk.Button)
                          and w.cget('text') == '运行 SAM 2 点提示分割')
        click_pixel(app, positive)
        run_button.invoke()
        prior = app.current_mask_full
        raw = app.sam2_segmenter.segment_with_points(image, [positive], [1], match_appearance=True)
        expected = single_polygon_mask(raw, [positive], [1])
        assert prior is not None and np.array_equal(prior, expected) and prior[positive[1], positive[0]]
        click_pixel(app, negative, background=True)
        run_button.invoke()
        corrected = app.current_mask_full
        raw = app.sam2_segmenter.segment_with_points(image, [positive, negative], [1, 0],
                    previous_mask=prior, match_appearance=True, expand_from_positive=False)
        expected = single_polygon_mask(raw, [positive, negative], [1, 0])
        assert corrected is not None and np.array_equal(expected, corrected)
        assert corrected[positive[1], positive[0]] and not corrected[negative[1], negative[0]]
        assert not (corrected & ~prior).any()
        wide = np.tile(crop, (1, 5, 1))
        sliding = app.sam2_segmenter.sliding_window_inference(wide, [positive], [1], window_size=1536,
                                                            stride=768, match_appearance=True)
        far_x = 4 * crop.shape[1]
        assert sliding[positive[1], positive[0]+far_x], 'An unclicked distant window lost the repeated sample'
    print('Verified real Tk mouse prompts and deployed SAM output parity on a repeated mural patch.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deployed', action='store_true', help='Also run the deployed SAM on a real mural crop')
    args = parser.parse_args()
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        source = root / 'synthetic.png'
        rgb = np.zeros((640, 960, 3), dtype=np.uint8)
        Image.fromarray(rgb).save(source)
        with patch('torch.cuda.is_available', return_value=False):
            verify(root, source, rgb)
        if args.deployed:
            verify_deployed(root)
    print('Verified Ctrl+click on the Tk canvas, native crop coordinates, previous masks, save, selected contour and sliding prompts.')


if __name__ == '__main__':
    main()
