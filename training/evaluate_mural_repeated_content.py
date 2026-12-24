"""Controlled cross-region transfer on paired copies of actual annotated mural crops."""

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from mural_negative_refinement import refine_negative_mask
from mural_prompt_appearance import match_embedded_content
from training.evaluate_auto_workflow import SAM_WEIGHTS
from training.evaluate_mural import file_digest, load_segmenter
from training.evaluate_mural_negative_clicks import cases, error_point, frozen_predict
from training.evaluate_mural_prompt_appearance import OUT, ARMS, overlap, mean, fraction
from training.finetune_mural import write_json


def save_example(canvas, target, prior, predictions, point, negative, meta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    font_file = Path("C:/Windows/Fonts/msyh.ttc")
    font = FontProperties(fname=font_file) if font_file.exists() else None
    fg = np.array([0, 214, 212], dtype=np.float32)
    removed = np.array([255, 150, 48], dtype=np.float32)
    clean = np.zeros_like(prior)
    captions = (("输入正点", "原单实例法", "相似内容匹配"), ("输入负点与初始轮廓", "原方法修正", "相似内容修正"))
    truth = np.tile(target, (1, 2))
    contours, _ = cv2.findContours(truth.view(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    fig, axes = plt.subplots(2, 3, figsize=(16, 6.25))
    for row in range(2):
        masks = [clean if row == 0 else prior] + [predictions[arm][row] for arm in ARMS]
        for col, (ax, mask) in enumerate(zip(axes[row], masks)):
            tinted = canvas.astype(np.float32)
            tinted[mask] = .42 * tinted[mask] + .58 * fg
            if row == 1 and col > 0:
                lost = prior & ~mask
                tinted[lost] = .35 * tinted[lost] + .65 * removed
            shown = np.rint(tinted).astype(np.uint8)
            cv2.drawContours(shown, contours, -1, (255, 255, 255), 1)
            ax.imshow(shown)
            ax.axvline(target.shape[1]-.5, color="#eeeeee", linewidth=.8, linestyle="--")
            ax.plot(*point, marker="o", color="#44de53", markeredgecolor="#102712", markersize=5.5)
            if row == 1:
                ax.plot(*negative, marker="X", color="#f24a94", markeredgecolor="white", markersize=6.5)
            ax.set_title(captions[row][col], fontproperties=font, fontsize=13)
            ax.set_axis_off()
    fig.suptitle("相同壁画纹理在 384 像素外再次出现，只点击左半边", fontproperties=font, fontsize=17, y=.975)
    fig.text(.5, .05, "绿点为正点，红叉为负点。白线为人工轮廓，青色为分割结果，橙色为本次剔除区域。",
             ha="center", fontproperties=font, fontsize=11)
    fig.text(.5, .012, f"东墙固定示例  {Path(meta['image']).name}  ·  实例 {meta['target']}  ·  右图为左图内容原样复制",
             ha="center", fontproperties=font, fontsize=10)
    fig.subplots_adjust(hspace=.18, wspace=.035, left=.012, right=.988, top=.88, bottom=.095)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "repeated_content_example.png", dpi=145)
    plt.close(fig)


def selected_crops():
    groups, _, manifest, _ = cases("east")
    by_label = defaultdict(list)
    for path in sorted(groups):
        for index, obj in sorted(groups[path], key=lambda pair: pair[0]):
            by_label[obj.name].append((path, index, obj))
    for label in sorted(by_label):
        for path, index, obj in by_label[label][:2]:
            image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            target, (point,), _ = obj.tensors(1, False)
            h, w = target.shape
            side = min(384, h, w)
            x0, y0 = np.clip(np.array(point) - side//2, [0, 0], [w-side, h-side]).tolist()
            box = np.s_[y0:y0+side, x0:x0+side]
            yield (dict(image=path.as_posix(), png_sha256=file_digest(path), target=index,
                        label=label, crop_xywh=[x0, y0, side, side], manifest_sha256=file_digest(manifest)),
                   image[box], target[box].astype(bool), (point[0]-x0, point[1]-y0))


@torch.inference_mode()
def run():
    sources = [Path(__file__), Path("mural_prompt_appearance.py"), Path("sam2_segmenter.py"),
               Path("mural_negative_refinement.py"), Path("mural_point_postprocessing.py"),
               Path("training/evaluate_mural_prompt_appearance.py")]
    hashes = {p.name: file_digest(p) for p in sources}
    model = load_segmenter(SAM_WEIGHTS)
    rows = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    for meta, crop, target, point in selected_crops():
        side = target.shape[1]
        # Deliberate ten-pixel outward error around both identical reference boundaries.
        dilated = cv2.dilate(target.view(np.uint8), kernel).astype(bool)
        ring = dilated & ~target
        negative = error_point(ring)
        if negative is None:
            raise ValueError(f"Crop lacks a simulated outward error: {meta}")
        prior = np.tile(dilated, (1, 2))
        for shift in (0, 8):
            copied = np.clip(crop.astype(np.int16) + shift, 0, 255).astype(np.uint8)
            canvas = np.concatenate([crop, copied], axis=1)
            shape = canvas.shape[:2]
            model.predictor.set_image(canvas)
            record = dict(**meta, rgb_copy_shift=shift, positive=point, negative=negative,
                          duplicate_offset=side)
            example = {} if not rows else None
            for arm in ARMS:
                points = [point, negative]
                if arm == "previous":
                    selected = frozen_predict(model, shape, [point], [1])
                    corrected = refine_negative_mask(model.predictor, points, [1, 0], shape, previous_mask=prior)
                else:
                    selected = match_embedded_content(model.predictor, canvas, [point], [1])
                    corrected = match_embedded_content(model.predictor, canvas, points, [1, 0],
                                                       previous_mask=prior, expand_from_positive=False)
                if example is not None:
                    example[arm] = (selected, corrected)
                remote = selected[:, side:]
                retained = corrected[:, side:]
                record[arm] = dict(counterpart_positive_selected=bool(remote[point[1], point[0]]),
                                   counterpart_negative_excluded=not bool(retained[negative[1], negative[0]]),
                                   remote_overlap=overlap(remote, target),
                                   remote_lesion_recall=fraction(np.count_nonzero(remote & target), target.sum()),
                                   remote_ring_removed=fraction(np.count_nonzero(ring & ~retained), ring.sum()),
                                   remote_true_retention=fraction(np.count_nonzero(target & retained), target.sum()))
            if example is not None:
                save_example(canvas, target, prior, example, point, negative, meta)
            rows.append(record)
    if hashes != {p.name: file_digest(p) for p in sources}:
        raise RuntimeError("Code changed during repeat-content test")
    summary = {}
    for shift in (0, 8):
        group = [r for r in rows if r["rgb_copy_shift"] == shift]
        scores = {"crops": len(group)}
        for arm in ARMS:
            scores[arm] = {key: mean(r[arm][key] for r in group)
                           for key in ("remote_lesion_recall", "remote_ring_removed", "remote_true_retention")}
            scores[arm]["remote_iou"] = mean(r[arm]["remote_overlap"]["iou"] for r in group)
            for key in ("counterpart_positive_selected", "counterpart_negative_excluded"):
                scores[arm][key] = sum(r[arm][key] for r in group)
        summary[shift] = scores
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "repeated_east_crops.json",
               dict(protocol="Controlled repeated material test. Select two east development instances per "
                    "class in deterministic path/index order from the prespecified six-per-class subset. "
                    "Copy a 384px square native-resolution crop containing the positive horizontally. "
                    "Right half is identical or has +8 RGB values with 8-bit clipping. Click only the left. "
                    "For the negative test both methods receive the same prior, a 10px outward dilation of "
                    "both mirrored target masks, then add a negative at the deepest part of the left false ring. "
                    "All outcomes measure the right copy alone. This controlled test is distinct from "
                    "the naturally occurring external tile replay.",
                    code_sha256=hashes, checkpoint_sha256=file_digest(SAM_WEIGHTS), summary=summary, cases=rows))
    print(summary, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run()
