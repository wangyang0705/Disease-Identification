"""Run the operator-only, no-timing review with frozen deployed models."""

import argparse
from contextlib import contextmanager
from copy import copy
import os
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
import numpy as np

from mural_app import SAM2MuralApp
from training.mural_field_records import (MODELS, OUTPUT, PACKET, ROOT, digest, load_packet, load_record,
                                          record_path, same_region, save_record)


@contextmanager
def review_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.session.lock').open('a+b') as handle:
        if handle.tell() == 0:
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError('已有一个复核窗口正在使用这个批次。') from error
        yield


class FieldReview(SAM2MuralApp):
    def __init__(self, root, packet, output, rows):
        self.packet, self.output, self.rows = packet, output, rows
        self.current = self.initial = None
        self.disabled = False
        tools = ttk.Frame(root)
        tools.pack(side=tk.TOP, fill=tk.X, padx=8, pady=3)
        self.trial_status = tk.StringVar(root, value='正在准备盲审图块')
        ttk.Label(tools, textvariable=self.trial_status).pack(side=tk.LEFT, padx=8)
        ttk.Button(tools, text='提交本图并继续', command=self.submit).pack(side=tk.RIGHT, padx=4)
        ttk.Button(tools, text='剔除全部剩余候选', command=self.reject_remaining).pack(side=tk.RIGHT, padx=4)
        super().__init__(root, allow_classifier_switch=False, online_learning=False,
                         refine_negatives=False, single_polygon_results=False)
        root.title('壁画病害人工复核（不计时）')
        root.after_idle(self.open_image)

    def open_image(self):
        if self.current is not None or self.is_segmenting:
            self.status_var.set('请先提交当前图块，程序会自动打开下一张。')
            return
        for i, row in enumerate(self.rows, 1):
            path = record_path(self.output, row['filename'])
            if path.exists() and load_record(path, row)[0]['complete']:
                continue
            self.current, self.initial = row, None
            self.trial_status.set(f"第 {i}/{len(self.rows)} 张  {row['filename']}  ·  请点“开始自动分割”生成候选或恢复进度")
            super().open_image(str(self.packet / 'Images' / row['filename']))
            return
        messagebox.showinfo('盲审完成', f'已提交全部 {len(self.rows)} 张图块。')
        self.root.destroy()

    def record_type_feedback(self, result, old_type, new_type):
        # Keep reviewed types in the experiment export and isolate future predictions from this review.
        return ""

    def apply_classifier_feedback(self, probs, mask_full):
        return probs

    def save_all_results(self):
        self.submit()

    def _save(self, complete):
        path = record_path(self.output, self.current['filename'])
        save_record(path, self.current, self.original_image.shape[:2], self.initial,
                    self.saved_results, self.pending_candidates, complete=complete)

    def _restore(self, path):
        meta, initial, confirmed = load_record(path, self.current)
        if (meta['complete'] or meta['shape'] != list(self.original_image.shape[:2])
                or len(initial) != len(self.initial)
                or any(a.candidate_id != b.candidate_id or not same_region(a, b) for a, b in zip(initial, self.initial))):
            raise ValueError('原始候选与上次存档不一致，已保留原存档。')
        pending = set(meta['pending'])
        self.pending_candidates = [r for r in self.pending_candidates if r.candidate_id in pending]
        # Manual regions added before the reviewer clicked Start also belong to this image.
        self.saved_results = confirmed + self.saved_results
        for r in confirmed:
            self._assign_type(r, r.disease_type)
        self.pending_preview = None
        if self.pending_candidates:
            full = np.zeros(self.original_image.shape[:2], np.uint8)
            for r in self.pending_candidates:
                y, x, bottom, right = r.bbox
                full[y:bottom, x:right] |= r.mask
            self.pending_preview = cv2.resize(full, self.preview_image.shape[1::-1], interpolation=cv2.INTER_NEAREST)

    def _refresh_review(self, selected=None):
        if self.current is not None and self.auto_completed and not self.disabled:
            try:
                if self.initial is None:
                    expected = {str((ROOT / p).resolve()) for p in MODELS}
                    actual = {str(Path(p).resolve()) for p in (
                        self.sam2_segmenter.loaded_weights_path, self.auto_segmenter.unet.checkpoint_path)}
                    if actual != expected:
                        raise ValueError('实际加载的模型与冻结权重不一致。')
                    self.initial = tuple(copy(r) for r in self.pending_candidates)
                    path = record_path(self.output, self.current['filename'])
                    if path.exists():
                        self._restore(path)
                    self.trial_status.set(f"{self.current['filename']}  ·  审核橙色候选，检查全图漏检后提交")
                self._save(False)
            except Exception as exc:
                self.disabled = True
                self.trial_status.set('存档失败，请关闭窗口并重新打开，处理后再提交。')
                messagebox.showerror('复核存档异常', str(exc))
        super()._refresh_review(selected=selected)

    def reject_remaining(self):
        if self.is_segmenting or self.disabled or not self.pending_candidates:
            return
        if messagebox.askyesno('剔除剩余候选', f'剔除全部 {len(self.pending_candidates)} 个待审候选？已保存轮廓会保留。'):
            if self.correction_target in self.pending_candidates:
                self._reset_draft()
            self.pending_candidates = []
            self.pending_preview = None
            self._refresh_review()

    def submit(self):
        if self.disabled or self.current is None or self.is_segmenting:
            self.status_var.set('请等待自动分割和存档完成。')
            return
        if self.initial is None:
            self.status_var.set('请先点击“开始自动分割”生成本图的盲审候选。')
            return
        if self.pending_candidates:
            messagebox.showinfo('还有待审候选', '请逐项接受、修正或剔除；已检查的其余假阳性可使用“剔除全部剩余候选”。')
            return
        if (self.current_points or self.manual_points or self.correction_target is not None
                or self.current_mask_full is not None or self.global_mask_full is not None):
            messagebox.showinfo('还有未保存操作', '请先保存轮廓，或清除当前草稿和带点滑窗结果。')
            return
        count = len(self.saved_results)
        description = f'保留 {count} 个病害轮廓' if count else '确认全图无可见病害，保留 0 个轮廓'
        if not messagebox.askyesno('确认提交', f'已检查全图并完成补标？本图将{description}。'):
            return
        self._save(True)
        self.current = self.initial = None
        self.open_image()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet', type=Path, default=PACKET)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--check', action='store_true', help='verify inputs without opening a window')
    args = parser.parse_args()
    rows = load_packet(args.packet)
    for rel, expected in MODELS.items():
        if digest(ROOT / rel) != expected:
            raise ValueError(f'Frozen model checksum mismatch: {rel}')
    if args.check:
        completed = sum(load_record(path, row)[0]['complete'] for row in rows
                        if (path := record_path(args.output, row['filename'])).is_file())
        print(f'Verified {len(rows)} blinded images, 2 frozen checkpoints, {completed} submitted reviews.')
        return
    with review_lock(args.output):
        root = tk.Tk()
        FieldReview(root, args.packet, args.output, rows)
        root.mainloop()


if __name__ == '__main__':
    main()
