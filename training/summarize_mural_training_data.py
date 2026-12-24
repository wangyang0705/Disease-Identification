"""Report building A zero-click training-data comparisons with paired, same-tile uncertainty."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from training.evaluate_mural_multiseed import SEEDS
from training.experiment_mural_training_data import OUT, read
from training.finetune_mural import write_json
from training.paired_mural_multiseed import BOOT_SEED, bootstrap_weights, pooled_rates, read_csv


def paired(directory):
    reports = [read(directory / f"seed_{seed}" / "sam-proposals_east_val.json") for seed in SEEDS]
    results = {}
    common = None
    for report in reports:
        base = read(report["original_archive"])
        deltas = {}
        for name, tiles in (("baseline", base["tiles"]), ("trial", report["tiles"])):
            rows = sorted(tiles, key=lambda r:r["image"])
            support = [(r["image"], r["instances"], r["auto"]["gt_pixels"], r["pixels"]) for r in rows]
            if common is None:
                common = support
                weights = bootstrap_weights(np.random.default_rng(BOOT_SEED), ["east"] * len(support))
            elif support != common:
                raise ValueError("Unpaired east validation references")
            counts = [dict(**r["auto"], targets=r["instances"], image_pixels=r["pixels"],
                           false_positive_pixels=r["auto"]["pred_pixels"] - r["auto"]["intersection"]) for r in rows]
            deltas[name] = pooled_rates(counts, weights)
        for endpoint in ("pixel_iou", "precision50", "recall70", "fp_fraction"):
            results.setdefault(endpoint, []).append(100*(deltas["trial"][endpoint]-deltas["baseline"][endpoint]))
    intervals = {}
    for name, distributions in results.items():
        draws = np.mean(distributions, axis=0)
        valid = draws[1:][np.isfinite(draws[1:])]
        intervals[name] = dict(delta_pp=float(draws[0]), ci95_pp=np.quantile(valid, [.025,.975]).tolist(),
                               valid_replicates=len(valid))
    write_json(directory / "paired_east_validation.json", dict(intervals=intervals, seed=BOOT_SEED, tiles=len(common),
               protocol="5000 paired tile bootstrap draws within east validation, average paired rate differences "
                        "across three fixed model seeds. Conditional on this validation sample and these models."))


def main(arm):
    directory = OUT / arm
    data = read_csv(directory / "per_seed.csv")
    gate = read(directory / "validation_gate.json")
    paired(directory)
    title = "重采样原有裂隙与线状背景" if arm == "existing_targeted" else "加入新审核的训练区域"
    lines = [f"# 自动分割训练对照：{title}", "", "## 训练样本与比较方法", ""]
    first = read(directory / "seed_42" / "metrics.json")
    if arm == "existing_targeted":
        base_population = read(Path("train_logs/mural_error_analysis/frontend/mining.json"))["tiles"]
        baseline = {r["image"]:(r["image_sha256"],r["ref_sha256"]) for r in base_population}
        population = read(directory / "sampling_population.json")
        if {r["image"]:(r["image_sha256"],r["annotation_sha256"]) for r in population} != baseline:
            raise ValueError("The original train images/labels differ from the archived training population")
        for seed in SEEDS:
            counts = read(directory / f"seed_{seed}" / "sampling_counts.json")
            if [sum(counts["targeted"][k].values()) for k in ("crack","background_line")] != [768,384]:
                raise ValueError(f"Unexpected sampling budget for seed {seed}")
        lines += ["三组种子均使用建筑 A 东墙既有 100 张人工训练图块和 1,351 个病害多边形。训练影像和标注逐张核对过原始归档的内容校验值。"
                  "其中 6 张含裂隙，共 15 个裂隙多边形。实验组每个种子的 3,072 次训练裁取中，768 次取在裂隙像素附近、384 次取在有深色细线响应的参考背景附近、其余 1,920 次沿用原采样。"
                  "背景采样仅根据线状响应和已有前景标注选点，不能据此判定这些深色像素的文保类别。新增加的是训练时的采样次数，新增人工标注数为 0。", ""]
    else:
        lines += [f"实验组含 {first['train_tiles']} 个训练图块和 {sum(first['train_polygon_counts'].values())} 个病害多边形。原组为 100 张、1,351 个多边形。"
                  "两组均沿用原训练采样，BCE 正类权重固定为原训练值。新增输入见训练清单。", ""]
    lines += ["U-Net 使用相同的 ImageNet ResNet18 初始化方式、训练增强、512 像素输入、16 轮 × 24 步 × 8 个裁块。"
              "随机种子均为 42、43、44，各自根据既定东墙验证平均图块 IoU 选择轮次和阈值。完整自动系统复用同一份 SAM 2 微调权重和原版自动提示规则。"
              "重新加载核对每个实验权重、验证图预测面积和交集像素，并重放原系统每组第一张图核对归档预测与实例评分。", "",
              "## 东墙验证结果", "", "28 张图、455 个病害实例，其中 8 个为裂隙。以下各项均对三个固定训练种子取均值。"
              "误报面积为整批 28 张图中落在人工病害前景以外的预测像素占全图像素的比例。", "",
              "| 自动流程 | 训练组 | 裂隙匹配数 / 8（IoU ≥ 0.50） | 总召回 ≥ 0.50 | 总精确率 ≥ 0.50 | 总召回 ≥ 0.70 | 像素 IoU | 误报面积 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for method, name in (("unet", "U-Net"), ("sam-proposals", "U-Net + SAM 2")):
        for setting, group in (("baseline","原训练"),("trial",title)):
            rows = [r for r in data if (r["method"], r["cohort"], r["setting"]) == (method,"east_val",setting)]
            values = [f"{100*mean(float(r[key]) for r in rows):.2f}%" for key in
                      ("recall50","precision50","recall70","pixel_iou","fp_fraction")]
            crack = mean(float(r["crack_tp50"]) for r in rows)
            lines.append(f"| {name} | {group} | {crack:.2f} | " + " | ".join(values) + " |")
    byseed = []
    for seed in SEEDS:
        result = read(directory / f"seed_{seed}" / "sam-proposals_east_val.json")
        t = read(directory / f"seed_{seed}" / "metrics.json")
        b,a = result["baseline"], result["trial"]
        byseed.append(f"| {seed} | {t['best_epoch']} / {t['validation']['threshold']:.2f} | "
                      f"{b['by_class']['crack']['tp50']} → {a['by_class']['crack']['tp50']} | "
                      f"{b['tp70']} → {a['tp70']} | {b['fp_pixels']:,} → {a['fp_pixels']:,} |")
    lines += ["", "| 种子 | 实验组选中轮次 / 阈值 | 完整系统裂隙匹配数（原 → 实验） | 全部病害严格匹配数（原 → 实验） | 误报像素数（原 → 实验） |",
              "|---:|---:|---:|---:|---:|", *byseed, ""]
    ctrl = [r for r in data if r["method"] == "sam-proposals" and r["cohort"] == "west_controls"]
    old, new = (100*mean(float(r["healthy_fp_fraction"]) for r in ctrl if r["setting"] == group)
                for group in ("baseline","trial"))
    lines += [f"A 西墙的 4 张既有健康对照上，完整系统误报面积占比（三种子均值）为 {old:.2f}% → {new:.2f}%。"
              "该结果作为误报的补充描述，未参与新模型入选。", ""]
    paired_rows = read(directory / "paired_east_validation.json")["intervals"]
    for key, name in (("pixel_iou", "汇总像素 IoU"),("recall70","严格实例召回率")):
        s = paired_rows[key]
        lo, hi = s["ci95_pp"]
        lines.append(f"- 完整系统{name}的配对差为 {s['delta_pp']:+.2f} 个百分点，按验证图块重采样的 95% 区间为 {lo:+.2f} 至 {hi:+.2f}。")
    verdict = (f"达到预设标准，选中种子 {gate['selected_seed']}。" if gate["passed"] else
               "未达到预设入选标准，部署继续使用原权重。")
    lines += ["", verdict + "三种子及逐图块、逐类结果已记录。只对建筑 A 验证区做了选型，未用预留的建筑 B 图块调参。",
              "[入选判断](validation_gate.json) · [逐种子汇总](per_seed.csv) · [逐类匹配](per_class.csv) · "
              "[逐图结果](per_tile.csv) · [配对区间](paired_east_validation.json) · [预设实验方案](../protocol.md)", "",
              "## 复现", "", "```powershell"]
    manifest = " --extra-manifest mural_dataset_east/train_supplement_01/train_manifest.json" if arm == "extra_reviewed" else ""
    lines += [rf".\run_mural_gpu.cmd -m training.experiment_mural_training_data {arm}{manifest}",
              rf".\run_mural_gpu.cmd -m training.evaluate_mural_training_data {arm}",
              rf".\run_mural_gpu.cmd -m training.summarize_mural_training_data {arm}", "```", ""]
    (directory / "建筑A自动分割对照.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("existing_targeted", "extra_reviewed"))
    main(parser.parse_args().arm)
