"""Verify explicit corrections and frozen review paths using a temporary feedback directory."""

import contextlib
import io
import json
import sqlite3
import sys
import tempfile
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import main as launcher
import mural_app
from mural_app import CLASSIFIER_CHOICES, SAM2MuralApp
from segmentation_result import SegmentationResult
from training.run_mural_field_review import FieldReview


MEMORY_FILE = Path('classifier_feedback_samples/correction_memory.sqlite3')


def active_entries(root):
    database = root / MEMORY_FILE
    if not database.is_file():
        return 0
    with contextlib.closing(sqlite3.connect(f'{database.as_uri()}?mode=ro', uri=True)) as connection:
        return connection.execute('SELECT COUNT(*) FROM corrections WHERE label IS NOT NULL').fetchone()[0]


def select(app, result):
    items = app.pending_candidates + app.saved_results
    app.results_listbox.selection_clear(0, tk.END)
    app.results_listbox.selection_set(items.index(result))
    assert app._selected_result() is result


def pending(app, mask):
    result = SegmentationResult.components(mask)[0]
    app.pending_candidates = [result]
    app.pending_preview = mask.copy()
    app.update_results_list()
    select(app, result)
    return result


def descendants(widget):
    for child in widget.winfo_children():
        yield child
        yield from descendants(child)


def click_edit_dialog(app, label):
    """Click the real embedded toolbar and modal controls; None closes the dialog without confirming."""
    actions = []

    def act():
        dialog = next(child for child in app.root.winfo_children() if isinstance(child, tk.Toplevel))
        try:
            if label is None:
                dialog.destroy()
            else:
                radio = next(w for w in descendants(dialog) if isinstance(w, ttk.Radiobutton) and w.cget('text') == label)
                radio.invoke()
                confirm = next(w for w in descendants(dialog) if isinstance(w, ttk.Button) and w.cget('text') == '确认')
                confirm.invoke()
            actions.append(label)
        finally:
            if dialog.winfo_exists():
                dialog.destroy()

    button = next(w for w in descendants(app.root) if isinstance(w, ttk.Button) and w.cget('text') == '修改类型')
    app.root.after(10, act)
    button.invoke()
    assert actions == [label], 'Manual correction dialog did not open or complete'


def verify_redraw_preview(app, nearby, moved, corrected, moved_base):
    for binary, label, source in ((nearby, corrected, 'overlap'), (moved, moved_base, 'base')):
        assert app.auto_predict_disease_type(binary)[0] == label
        assert app.last_classifier_decision.source == source
        pending(app, binary)
        app.preview_selected_type()
        assert app.last_classifier_decision.label == label and app.last_classifier_decision.source == source
        assert label in app.status_var.get()


@contextlib.contextmanager
def daily_gui(root, source=None):
    window = tk.Tk()
    window.withdraw()
    # Exercise main.py's real embedded segmentation window, keeping the latest app reachable after it closes.
    apps = []

    def capture(frame, **kwargs):
        app = SAM2MuralApp(frame, **kwargs)
        apps.append(app)
        return app

    try:
        with (patch.object(mural_app, 'current_dir', str(root)), patch.object(mural_app, 'SAM2MuralApp', capture),
              patch.object(SAM2MuralApp, 'load_sam2_model'),
              patch.object(launcher.tk, 'Tk', return_value=window), patch.object(window, 'mainloop'),
              patch.object(sys, 'argv', ['main.py'])):
            launcher.main()
            app, = apps
            # Run the real image-job work and completion paths synchronously, including during open_image.
            def run_job(work, complete, failed=None, **kwargs):
                try:
                    output = work(lambda *_: None)
                except Exception as error:
                    if failed is None:
                        raise
                    failed(str(error))
                else:
                    complete(output)
            app._run_image_job = run_job
            if source is not None:
                app.open_image(str(source))
        yield app
    finally:
        window.destroy()
        assert all(app.correction_memory is None for app in apps), 'Closing the main window must release SQLite'


def verify_segmentation_button(root, image, rgb, mask):
    second = root / 'second_tile.png'
    second_rgb = rgb[:, ::-1].copy()
    Image.fromarray(second_rgb).save(second)
    with patch('mural_auto_proposals.SAMProposalSegmenter') as proposals, daily_gui(root / 'button') as app:
        buttons = {w.cget('text'): w for w in descendants(app.root) if isinstance(w, ttk.Button)}
        automatic = buttons['开始自动分割']
        assert automatic.instate(['disabled'])
        proposals.return_value.predict.return_value = mask
        with patch('mural_app.filedialog.askopenfilename', return_value=str(image)):
            buttons['打开图像'].invoke()
        app.root.update()
        assert np.array_equal(app.original_image, rgb) and app.auto_segmenter is None
        idle_status = app.auto_status_var.get()
        assert automatic.instate(['!disabled'])
        assert not app.is_segmenting and not app.auto_completed and not app.pending_candidates
        proposals.assert_not_called()

        buttons['多边形分割'].invoke()
        app.manual_points = [(10, 10), (25, 10), (20, 28)]
        assert app.complete_manual_polygon() and app.current_mask_full.any()
        buttons['保存当前分割'].invoke()
        saved, = app.saved_results
        assert saved.is_manual
        app.current_points, app.current_labels = [[30, 45]], [1]
        with (patch.object(app.sam2_segmenter, 'is_loaded', True),
              patch.object(app.sam2_segmenter, 'segment_with_points', return_value=mask) as prompt,
              patch.object(app, '_compute_visible_original_region', return_value=(0, 0, rgb.shape[1], rgb.shape[0]))):
            buttons['运行 SAM 2 点提示分割'].invoke()
            prompt.assert_called_once()
            assert np.array_equal(app.current_mask_full, mask)
        proposals.assert_not_called()

        automatic.invoke()
        proposals.assert_called_once()
        predict = proposals.return_value.predict
        predict.assert_called_once()
        assert np.array_equal(predict.call_args.args[0], rgb)
        assert app.auto_completed and len(app.pending_candidates) == 1 and app.saved_results == [saved]
        assert automatic.instate(['disabled'])
        automatic.invoke()
        predict.assert_called_once()

        with patch('mural_app.filedialog.askopenfilename', return_value=str(second)):
            buttons['打开图像'].invoke()
        app.root.update()
        assert np.array_equal(app.original_image, second_rgb)
        assert app.auto_status_var.get() == idle_status and not app.auto_completed and not app.is_segmenting
        assert not app.pending_candidates and not app.saved_results and app.pending_preview is None
        assert app.current_mask_full is None and not app.current_points
        predict.assert_called_once()
        assert automatic.instate(['!disabled'])
        predict.side_effect = RuntimeError('simulated unavailable checkpoint')
        automatic.invoke()
        assert not app.auto_completed and automatic.instate(['!disabled']) and app.auto_segmenter is None
        predict.side_effect = None
        automatic.invoke()
        assert predict.call_count == 3 and np.array_equal(predict.call_args.args[0], second_rgb)
        assert app.auto_completed and len(app.pending_candidates) == 1


def verify(root):
    rng = np.random.default_rng(712)
    rgb = rng.integers(0, 256, (120, 150, 3), dtype=np.uint8)
    image = root / 'tile.png'
    Image.fromarray(rgb).save(image)
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    mask[27:69, 54:98] = True
    verify_segmentation_button(root, image, rgb, mask)
    nearby = np.roll(mask, (1, 2), axis=(0, 1))
    moved = np.roll(mask, (48, 47), axis=(0, 1))
    assert np.count_nonzero(mask & nearby) / np.count_nonzero(mask | nearby) > .85
    assert not np.any(mask & moved)
    second = np.zeros_like(mask)
    second[62:92, 2:30] = True
    with daily_gui(root, image) as app:
        item = pending(app, mask)
        base = app._classify_component(item)[0]
        near_base = app.auto_predict_disease_type(nearby)[0]
        moved_before_training = app.auto_predict_disease_type(moved, use_correction_memory=False)
        changed, alternate = [label for label in app.cls_class_to_idx if label not in {base, near_base}][:2]
        app.auto_use_prediction.set(False)
        with patch.object(app, 'ask_disease_type', return_value=None):
            app.accept_candidate()
        assert app.pending_candidates == [item] and active_entries(root) == 0
        with patch.object(app, 'ask_disease_type', return_value=base):
            app.accept_candidate()
        assert item.disease_type == base and active_entries(root) == 0
        select(app, item)
        with patch('mural_app.messagebox.askyesno', return_value=True):
            app.delete_selected_result()
        item = pending(app, mask)
        with patch.object(app, 'ask_disease_type', return_value=changed):
            app.accept_candidate()
        assert item.disease_type == changed and active_entries(root) == 1
        assert app.classifier_head.count == 1 and '已训练并启用' in app.status_var.get()
        first_head = app.classifier_head.to_bytes()
        assert app.auto_predict_disease_type(mask)[0] == app._classify_component(item)[0] == changed

        select(app, item)
        app.preview_selected_type()
        assert item.disease_type == changed and active_entries(root) == 1
        click_edit_dialog(app, None)
        assert item.disease_type == changed and active_entries(root) == 1 and app.classifier_head.to_bytes() == first_head
        click_edit_dialog(app, alternate)
        assert item.disease_type == alternate and app._classify_component(item)[0] == alternate
        alternate_head = app.classifier_head.to_bytes()
        assert app.classifier_head.count == 1 and alternate_head != first_head
        moved_after_training = app.auto_predict_disease_type(moved, use_correction_memory=False)
        assert moved_after_training != moved_before_training
        moved_base = moved_after_training[0]
        verify_redraw_preview(app, nearby, moved, alternate, moved_base)
        assert active_entries(root) == 1
        # The adapted model persists across restarts and is specific to this checkpoint.
        baseline_second = app.auto_predict_disease_type(second)[0]
        names = list(CLASSIFIER_CHOICES)
        app.classifier_choice.set(names[1])
        app.switch_disease_classifier()
        legacy_prediction = app._classify_component(item)[0]
        app.classifier_choice.set(names[0])
        app.switch_disease_classifier()
        assert app._classify_component(item)[0] == alternate and active_entries(root) == 1

        select(app, item)
        with patch('mural_app.messagebox.askyesno', return_value=True):
            app.delete_selected_result()
        assert not app.saved_results and active_entries(root) == 1

    with daily_gui(root, image) as app:
        assert app.classifier_head.to_bytes() == alternate_head
        assert app.auto_predict_disease_type(moved, use_correction_memory=False) == moved_after_training
        assert app.auto_predict_disease_type(mask)[0] == alternate
        verify_redraw_preview(app, nearby, moved, alternate, moved_base)
        assert app.auto_predict_disease_type(second)[0] == baseline_second
        app.classifier_choice.set(names[1])
        app.switch_disease_classifier()
        assert app.auto_predict_disease_type(mask)[0] == legacy_prediction
        app.classifier_choice.set(names[0])
        app.switch_disease_classifier()
        item = pending(app, mask)
        app.auto_use_prediction.set(True)
        app.accept_candidate()
        select(app, item)
        with patch.object(app, 'ask_disease_type', return_value='未分类'):
            app.edit_selected_result_type()
        assert item.disease_type == '未分类' and active_entries(root) == 0
        assert app.classifier_head is None
        assert app.auto_predict_disease_type(moved, use_correction_memory=False) == moved_before_training
        assert app.auto_predict_disease_type(mask)[0] == base
        assert app.auto_predict_disease_type(nearby)[0] == near_base

        # Automatically classified batches, including later exports, must never create labels.
        other = pending(app, second)
        with patch('mural_app.messagebox.askyesno', return_value=True):
            app.accept_remaining_candidates()
        assert other in app.saved_results and active_entries(root) == 0
        export = root / 'export'
        export.mkdir()
        with patch('mural_app.filedialog.askdirectory', return_value=str(export)), patch('mural_app.messagebox.showinfo'):
            app.save_all_results()
        result_files = list(export.glob('*.json'))
        assert result_files and json.loads(result_files[0].read_bytes())['total_results'] == 2
        assert active_entries(root) == 0

        # Both the hand-drawn and the point-prompt single-save dialogs accept explicit corrections.
        app.auto_use_prediction.set(False)
        for binary, manual in ((mask, True), (second, False)):
            app.current_mask_full = binary
            app.is_manual_mode = manual
            app.current_points = [[7, 12], [49, 76]]
            app.current_labels = [1, 1]
            suggested = app.auto_predict_disease_type(binary, points=None if manual else app.current_points,
                                                      labels=None if manual else app.current_labels)[0]
            correction = next(label for label in app.cls_class_to_idx if label != suggested)
            with patch.object(app, 'ask_disease_type', return_value=correction):
                app.save_current_segmentation()
            saved = app.saved_results[-1]
            assert saved.disease_type == correction and app._classify_component(saved)[0] == correction
        assert active_entries(root) == 2

        # Replace an existing outline with a revised one and manually change its proposed type.
        select(app, saved)
        app.start_correction()
        revised = second.copy()
        revised[65:86, 25:39] = True
        app.current_mask_full = revised
        suggested = app.auto_predict_disease_type(revised)[0]
        correction = next(label for label in app.cls_class_to_idx if label != suggested)
        with patch.object(app, 'ask_disease_type', return_value=correction):
            app.save_current_segmentation()
        replacement = app.saved_results[-1]
        assert saved not in app.saved_results and replacement.name == saved.name
        assert replacement.disease_type == correction and app._classify_component(replacement)[0] == correction
        assert active_entries(root) == 3

    window = tk.Tk()
    window.withdraw()
    try:
        with patch.object(SAM2MuralApp, 'load_sam2_model'), patch.object(FieldReview, 'open_image'):
            experiment = FieldReview(window, root, root/'blinded_records', [])
            window.update_idletasks()
            experiment.original_image = rgb
            experiment.record_type_feedback(item, '裂隙', '水渍')
            assert experiment.auto_predict_disease_type(mask)[0] == base
            assert active_entries(root) == 3
    finally:
        window.destroy()

    verify_storage_recovery(root, image, mask, second, base)

    # A saved human label can already be right even when the newly selected model disagrees.
    with daily_gui(root / 'reconfirm', image) as app:
        item = pending(app, mask)
        app.accept_candidate()
        saved_type = next(name for name in app.cls_class_to_idx if name != item.disease_type)
        app._assign_type(item, saved_type)
        select(app, item)
        click_edit_dialog(app, saved_type)
        assert app.classifier_head.count == 1 and '已训练并启用' in app.status_var.get()
        revision = app.classifier_head_revision
        click_edit_dialog(app, saved_type)
        assert app.classifier_head_revision == revision


def edit_type(app, item, label):
    select(app, item)
    with patch.object(app, 'ask_disease_type', return_value=label):
        app.edit_selected_result_type()
    assert item.disease_type == label


def verify_storage_recovery(root, image, mask, second, base):
    names = list(CLASSIFIER_CHOICES)
    with daily_gui(root, image) as app:
        default_checkpoint = app.classifier_checkpoint_key
        first = pending(app, mask)
        app.accept_candidate()
        newest = next(label for label in app.cls_class_to_idx if label not in {first.disease_type, base})
        edit_type(app, first, newest)
        other = pending(app, second)
        app.accept_candidate()
        edit_type(app, other, '未分类')
        model_second = app.auto_predict_disease_type(second, use_correction_memory=False)
        app.classifier_choice.set(names[1])
        app.switch_disease_classifier()
        legacy_base = app._classify_component(first)[0]
        legacy = next(label for label in app.cls_class_to_idx if label not in {legacy_base, newest})
        edit_type(app, first, legacy)
        assert app._classify_component(first)[0] == legacy
        assert app.classifier_head.count == 1

    database = root / MEMORY_FILE
    # Replace the closed live DB; Windows will reject this if the GUI retained a file handle.
    database.rename(root / 'original.sqlite3')
    with daily_gui(root, image) as app:
        assert app.auto_predict_disease_type(mask)[0] == newest and app.last_classifier_decision.source == 'exact'
        nearby = np.roll(mask, (1, 2), axis=(0, 1))
        assert app.auto_predict_disease_type(nearby)[0] == newest and app.last_classifier_decision.source == 'overlap'
        label, score = app.auto_predict_disease_type(second)
        assert label == model_second[0] and np.isclose(score, model_second[1], atol=1e-6, rtol=0)
        assert app.last_classifier_decision.source == 'base'
        assert active_entries(root) == 2  # newest, revised outline; other has a tombstone.
        app.classifier_choice.set(names[1])
        app.switch_disease_classifier()
        assert app.auto_predict_disease_type(mask)[0] == legacy and app.last_classifier_decision.source == 'exact'
        assert active_entries(root) == 3

    database.rename(root / 'rebuilt.sqlite3')
    corrupt = b'not a SQLite database' * 20
    database.write_bytes(corrupt)
    with daily_gui(root) as app:
        assert app.correction_memory is None and '基础分类' in app.status_var.get()
        app.open_image(str(image))
        assert app.auto_predict_disease_type(mask)[0] == base
        item = pending(app, mask)
        app.accept_candidate()
        fallback_choice = next(label for label in app.cls_class_to_idx if label not in {newest, base})
        edit_type(app, item, fallback_choice)
        assert database.read_bytes() == corrupt
    database.rename(root / 'corrupt.bin')
    # Lose the visual evidence for the latest two decisions while older, superseded PNGs remain available.
    rows = [json.loads(line) for line in (root / 'classifier_feedback.jsonl').read_text(encoding='utf8').splitlines()]
    for label, component in ((fallback_choice, 'crop'), ('未分类', 'mask')):
        last = next(row for row in reversed(rows)
                    if row['checkpoint_sha256'] == default_checkpoint and row['new_type'] == label)
        archived = Path(last['sample_paths'][component])
        assert archived.resolve().is_relative_to(root.resolve())
        archived.rename(archived.with_suffix('.unavailable'))
    with daily_gui(root, image) as app:
        assert app.auto_predict_disease_type(mask)[0] == fallback_choice and app.last_classifier_decision.source == 'exact'
        expected = app.auto_predict_disease_type(second, use_correction_memory=False)
        label, score = app.auto_predict_disease_type(second)
        assert label == expected[0] and np.isclose(score, expected[1], atol=1e-6, rtol=0)
        assert app.last_classifier_decision.source == 'base'
        app.auto_predict_disease_type(nearby)
        assert app.last_classifier_decision.source == 'base'


def main():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        with patch.object(mural_app, 'current_dir', str(root)), patch('torch.cuda.is_available', return_value=False):
            with contextlib.redirect_stdout(io.StringIO()):
                verify(root)
    print('Verified main.py GUI, on-demand automatic segmentation, prompt/manual workflows, both classifiers, corrections, same-image redraws, retraction, bulk/export, '
          'frozen review, window close, archive rebuild, and damaged database/archived image recovery.')


if __name__ == '__main__':
    main()
