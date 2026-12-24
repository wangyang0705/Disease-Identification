"""Plot the frozen workflow metrics from saved per-tile counts, including healthy tiles."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


ROOT = Path("train_logs/mural_auto_v1")
WORKFLOW = ROOT / "evaluation/sam-proposals/workflow"
COHORTS = {
    "East wall holdout": ["east_test"],
    "West wall pilot": ["west_pilot", "west_controls"],
    "West wall fixed tiles": ["fixed_02"],
    "External building": ["141122-0144"],
}
METRICS = {
    "Detected lesions": ("tp50", "instances"),
    "Lesions with IoU ≥ 0.70": ("tp70", "instances"),
    "All damage pixels": ("intersection", "union"),
}
STAGES = {"auto": ("Zero clicks", "#175D82", "o"), "corrected": ("After simulated corrections", "#B55C2B", "D")}


def bootstrap_indices(groups):
    # Paired tile draws within building wall; in the pilot preserve the original
    # reviewed-negative versus selected-positive composition as two strata.
    rng = np.random.default_rng(42)
    draws = []
    for group in sorted(set(groups)):
        ids = np.flatnonzero(np.array(groups) == group)
        draws.append(rng.choice(ids, (10000, len(ids)), replace=True))
    return np.concatenate(draws, axis=1)


def estimate(rows, stage, numerator, denominator, indices):
    top = np.array([row[stage][numerator] for row in rows])
    bottom = np.array([row["instances"] if denominator == "instances" else row[stage][denominator] for row in rows])
    tops = top[indices].sum(axis=1)
    bottoms = bottom[indices].sum(axis=1)
    valid = bottoms > 0
    ci = np.quantile(tops[valid] / bottoms[valid], [.025, .975])
    return int(top.sum()), int(bottom.sum()), float(top.sum() / bottom.sum()), *ci, int(valid.sum())


def main():
    output = ROOT / "publication_figures"
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(10.7, 3.85), sharey=True)
    labels, data = [], []
    for row_number, (name, sources) in enumerate(COHORTS.items()):
        rows, groups = [], []
        for source in sources:
            directory = WORKFLOW / source
            tiles = json.loads((directory / "tiles.json").read_bytes())
            if source == "141122-0144":
                walls = json.loads((directory / "by_wall.json").read_bytes())["walls"]
                wall_id = {image: wall for wall, group in walls.items() for image in group["images"]}
                groups.extend(wall_id[Path(tile["image"]).name] for tile in tiles)
            else:
                groups.extend([source] * len(tiles))
            rows.extend(tiles)
        indices = bootstrap_indices(groups)
        labels.append(f"{name}\n{len(rows)} tiles · {sum(t['instances'] for t in rows)} lesions")
        for ax, (metric, (num, den)) in zip(axes, METRICS.items()):
            for stage, (_, color, marker) in STAGES.items():
                numerator, denominator, score, low, high, n = estimate(rows, stage, num, den, indices)
                y = row_number + (-.15 if stage == "auto" else .15)
                ax.hlines(y, low*100, high*100, color=color, lw=1.7)
                ax.plot(score*100, y, marker=marker, color=color, ms=6, markeredgecolor="white",
                        markeredgewidth=.7)
                data.append(dict(cohort=name, tiles=len(rows), metric=metric, stage=stage,
                                 numerator=numerator, denominator=denominator, score=score,
                                 tile_ci_low=low, tile_ci_high=high, valid_bootstrap_draws=n))
    for ax, title, unit in zip(axes, METRICS, ["Recall at IoU ≥ 0.50 (%)", "Recall at IoU ≥ 0.70 (%)", "Pooled pixel IoU (%)"]):
        ax.set(title=title, xlabel=unit, xlim=(-2, 102), xticks=[0,25,50,75,100])
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DCDCDC", lw=.75)
        ax.tick_params(length=0, pad=5)
        for side in ("left","right","top"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#B8B8B8")
    axes[0].set_yticks(np.arange(len(labels)), labels, fontsize=9)
    axes[0].set_ylim(len(labels)-.5, -.5)
    legend = [Line2D([], [], color=color, marker=marker, label=name, lw=1.5)
              for name, color, marker in STAGES.values()]
    fig.legend(handles=legend, loc="lower center", frameon=False, ncol=2)
    fig.subplots_adjust(left=.18, right=.99, top=.88, bottom=.24, wspace=.13)
    fig.savefig(output/"cohort_performance.png", dpi=300, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)
    with (output/"cohort_performance.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    main()
