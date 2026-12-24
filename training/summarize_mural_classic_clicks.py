"""Join fixed-click results and estimate paired differences by resampling wall tiles."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from training.finetune_mural import write_json
from training.prepare_external_repeat import PACKET


CLASSIC = Path("train_logs/mural_classic_comparison/building_b.json")
SAM = Path("train_logs/mural_prompt_appearance/building_b.json")
METHODS = {"grabcut": "GrabCut（点提示初始化）", "random_walker": "Random Walker（随机游走）",
           "previous": "原部署交互算法", "appearance": "当前正负点外观匹配算法"}


def index(rows):
    indexed = {(r["image"], r["target"], r["clicks"]): r for r in rows}
    if len(rows) != len(indexed):
        raise ValueError("Duplicate fixed prompts in evaluation")
    return indexed


def tile_weights(manifest):
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    names = [r["filename"] for r in records]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate tile in manifest")
    walls = np.array([r["source"] for r in records])
    rng = np.random.default_rng(20261130)
    weights = np.zeros((5000, len(names)), np.int32)
    for wall in sorted(set(walls)):
        ids = np.flatnonzero(walls == wall)
        weights[:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)), size=len(weights))
    return names, weights


def main():
    classic, sam = [json.loads(p.read_bytes()) for p in (CLASSIC, SAM)]
    left, right = index(classic["cases"]), index(sam["cases"])
    if set(left) != set(right):
        raise ValueError("Unequal fixed-prompt instance lists")
    manifest = PACKET / "tiles.csv"
    if (classic["source_sha256"] != sam["source_files"]
            or classic["manifest_sha256"] != sam["manifest_sha256"]
            or classic["manifest_sha256"] != hashlib.sha256(manifest.read_bytes()).hexdigest()):
        raise ValueError("External tile or reference annotation hashes differ")
    tiles, weights = tile_weights(manifest)
    scores = {}
    for key, a in left.items():
        b = right[key]
        if any(a[k] != b[k] for k in ("label", "points", "signs")):
            raise ValueError(f"Unpaired prompts on {key}")
        if any(a["grabcut"][s]["reference"] != b["appearance"][s]["reference_pixels"]
               for s in ("instance", "same_class")):
            raise ValueError(f"Reference mask areas differ for {key}")
        scores[key] = dict(grabcut=a["grabcut"], random_walker=a["random_walker"],
                           previous=b["previous"], appearance=b["appearance"])
    summaries, pairs = {}, {}
    for clicks in (1, 3):
        keys = [k for k in scores if k[2] == clicks]
        sums = {name: np.zeros(len(tiles)) for name in METHODS}
        counts = np.zeros(len(tiles), np.int32)
        for k in keys:
            i = tiles.index(Path(k[0]).name)
            counts[i] += 1
            for name in METHODS:
                sums[name][i] += scores[k][name]["instance"]["iou"]
        draws_n = weights @ counts
        if np.any(draws_n == 0):
            raise ValueError("Bootstrap draw had no reference instances")
        summaries[str(clicks)] = summary = {}
        pairs[str(clicks)] = differences = {}
        for name in METHODS:
            ref = "instance"
            labels = sorted({left[k]["label"] for k in keys})
            summary[name] = dict(
                n=len(keys), mean_iou=float(sums[name].sum()/len(keys)),
                mean_dice=float(np.mean([scores[k][name][ref]["dice"] for k in keys])),
                same_class_union_mean_iou=float(np.mean([scores[k][name]["same_class"]["iou"] for k in keys])),
                class_macro_iou=float(np.mean([np.mean([scores[k][name][ref]["iou"] for k in keys
                                                       if left[k]["label"] == label]) for label in labels])))
        for comparator in ("grabcut", "random_walker", "previous"):
            delta = sums["appearance"] - sums[comparator]
            draws = weights @ delta / draws_n
            differences[comparator] = dict(difference_pp=100*float(delta.sum()/len(keys)),
                                           ci95_pp=(100*np.percentile(draws, [2.5, 97.5])).tolist())
    source_hash = {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (CLASSIC, SAM, manifest, Path(__file__))}
    write_json(CLASSIC.with_name("paired_results.json"), dict(
        instance_level_summary=summaries, appearance_minus_comparator=pairs, source_sha256=source_hash,
        paired_protocol="Same image, target, click budget, coordinates, signs and label checked for all arms. "
                        "5000 percentile bootstrap draws of tiles, within each source wall at its original "
                        "sample size. Include healthy tile with zero targeted trials. Each instance within a "
                        "tile receives the same draw count. Seed 20261130; differences in percentage points."))
    lines = ["# 经典方法与壁画系统的交互分割对比", "",
             "建筑 B 固定抽取东、西墙共 16 张图块，其中 15 张含 84 个病害，1 张健康图没有可提示的病害。"
             "以首次人工标注为参考。每个病害分别从空掩膜开始跑一正点、两正一负两种条件，四种方法逐例核对了相同的点位和正负标签。"
             "正点取目标内部距边缘最远像素，再取距首点最远的目标像素。负点按固定规则取目标外侧窄带中的一个像素。"
             "两种预算分别评估同一批 84 个目标。建筑 B 的标注此前已用于系统评估，本表是追加的回顾性对比。", "",
             "| 方法 | 一点平均 IoU | 一点平均 Dice | 一点类别宏 IoU | 三点平均 IoU | 三点平均 Dice | 三点类别宏 IoU |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for method, title in METHODS.items():
        metrics = [summaries[b][method][metric] for b in ("1", "3")
                   for metric in ("mean_iou", "mean_dice", "class_macro_iou")]
        lines.append("| " + title + " | " + " | ".join(f"{100*m:.2f}%" for m in metrics) + " |")
    grabcut_ratios = [np.median([r["grabcut"]["instance"]["predicted"] / r["grabcut"]["instance"]["reference"]
                               for r in left.values() if r["clicks"] == clicks]) for clicks in (1, 3)]
    lines += ["", "平均 IoU、平均 Dice 对各病害实例等权。类别宏 IoU 先在每类内求均值，再对五类等权。"
              "上述指标按被点击的单个病害轮廓计分。点初始化 GrabCut 常把大面积背景选入，预测面积与参考面积之比的中位数"
              f"在一点、三点条件分别为 {grabcut_ratios[0]:.1f} 和 {grabcut_ratios[1]:.1f} 倍。"
              "常规矩形输入下的 GrabCut 与同框 SAM 另行比较。[矩形提示对比](矩形提示对比.md)", "",
              "同图同类补充指标把该图中与所点病害同类别的所有标注取并集，每次点击的预测与这份并集计算 IoU。"
              "同类病害可能存在不同颜色或纹理。", "",
              "| 提示 | " + " | ".join(METHODS.values()) + " |", "|---|---:|---:|---:|---:|"]
    for budget, title in (("1", "一点"), ("3", "三点")):
        cells = [f"{100*summaries[budget][name]['same_class_union_mean_iou']:.2f}%" for name in METHODS]
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    lines += ["", "## 外观匹配相对各对照的平均实例 IoU 差值", "",
              "| 对照 | 一点差值及 95% 区间（百分点） | 三点差值及 95% 区间（百分点） |",
              "|---|---:|---:|"]
    for name, title in METHODS.items():
        if name == "appearance":
            continue
        cells = []
        for budget in ("1", "3"):
            pair = pairs[budget][name]
            lo, hi = pair["ci95_pp"]
            cells.append(f"{pair['difference_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    lines += ["", "每种方法均使用同一批图块。按照两面墙分层，对每面墙的 8 个图块有放回抽样 5,000 次，同一图块内的病害一并重采样。"
              "区间反映这两面墙内图块抽样的波动。点位由人工标注模拟。", "",
              "## 输入与复现", "",
              "- 两种经典方法直接处理原分辨率 1,024 × 1,024 图块，使用固定参数，无需模型训练。"
              "提示点扩展成半径 5 像素的硬种子，重叠处取最近提示。两种算法均使用一像素宽图像外缘作为固定背景先验，"
              "点击优先于外缘。贴边病害可能受该先验影响。分割过程只接收图像和点位。",
              "- GrabCut 以正点为中心，沿正点连线向两侧扩展 128 像素，用于初始化可能前景；其余位置初始化为可能背景。"
              "再用前背景颜色混合模型和图割迭代 5 次。该实验使用点提示适配。原方法也支持操作者提供矩形或笔画。"
              " [Rother 等，SIGGRAPH 2004](https://doi.org/10.1145/1015706.1015720)",
              "- Random Walker 使用四邻域、以 Lab 颜色差构建边权，求解像素先到达前景种子的概率，以 0.5 为分割阈值。"
              " [Grady，IEEE TPAMI 2006](https://doi.org/10.1109/TPAMI.2006.233)",
              "- 零点击自动分割另有 U-Net、DeepLabV3-ResNet18、SegFormer-B0、U-Net + SAM 2 在同一批图块的三种子对比。"
              "它按全图像素和一对一匹配统计检测结果，和已指定目标时的轮廓分割对应不同任务。"
              " [零点击经典方法对比](../mural_classic_auto/零点击经典方法对比.md)",
              "", "在项目根目录复现", "", "```powershell",
              r".\run_mural_gpu.cmd -m training.evaluate_mural_classic_clicks",
              r".\run_mural_gpu.cmd -m training.summarize_mural_classic_clicks", "```", "",
              "汇总命令读取两组逐例结果。[经典方法逐例数据](building_b.json) · "
              "[SAM 逐例数据](../mural_prompt_appearance/building_b.json) · [配对区间及校验值](paired_results.json)", ""]
    CLASSIC.with_name("经典交互分割对比.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    main()
