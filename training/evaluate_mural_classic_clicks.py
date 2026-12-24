"""Compare point-initialized GrabCut and seeded Random Walker on fixed mural clicks."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import scipy
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from training.evaluate_mural import file_digest
from training.evaluate_mural_negative_clicks import cases
from training.finetune_mural import write_json


OUT = Path("train_logs/mural_classic_comparison")
METHODS = ("grabcut", "random_walker")
RNG_SEED = 42
GRABCUT_ITERATIONS = 5
RANDOM_WALKER_BETA = 90.0


def seed_markers(shape, points, signs):
    """Hard Dirichlet seeds for both methods: a shared background rim and click disks."""
    height, width = shape
    markers = np.zeros(shape, np.uint8)
    markers[[0, -1], :] = 1
    markers[:, [0, -1]] = 1
    radius = max(1, round(min(shape) / 200))
    nearest = np.full(shape, radius ** 2 + 1, np.int32)
    for (x, y), positive in zip(points, signs):
        left, right = max(0, x-radius), min(width, x+radius+1)
        top, bottom = max(0, y-radius), min(height, y+radius+1)
        yy, xx = np.ogrid[top:bottom, left:right]
        d = (xx-x)**2 + (yy-y)**2
        current = nearest[top:bottom, left:right]
        take = (d <= radius**2) & (d <= current)
        markers[top:bottom, left:right][take] = 1 + positive
        current[take] = d[take]
    return markers


def grabcut(bgr, markers, points, signs):
    # GrabCut needs initial foreground/background appearance models. Give it a
    # probable-foreground capsule derived only from the positive clicks.
    radius = max(1, round(min(markers.shape) / 8))
    initial = np.full(markers.shape, cv2.GC_PR_BGD, np.uint8)
    fg = [point for point, sign in zip(points, signs) if sign]
    for p in fg:
        cv2.circle(initial, p, radius, cv2.GC_PR_FGD, -1)
    for a, b in zip(fg, fg[1:]):
        cv2.line(initial, a, b, cv2.GC_PR_FGD, 2 * radius)
    initial[markers == 1] = cv2.GC_BGD
    initial[markers == 2] = cv2.GC_FGD
    cv2.setRNGSeed(RNG_SEED)
    cv2.grabCut(bgr, initial, None, np.zeros((1, 65)), np.zeros((1, 65)),
                GRABCUT_ITERATIONS, cv2.GC_INIT_WITH_MASK)
    return (initial == cv2.GC_FGD) | (initial == cv2.GC_PR_FGD)


def pixel_laplacian(bgr):
    """Undirected four-neighbour colour-weighted graph at native pixel resolution."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32) / 255
    height, width = lab.shape[:2]

    def weight(delta):
        squared_distance = np.einsum("ijk,ijk->ij", delta, delta)
        return np.exp(-RANDOM_WALKER_BETA * squared_distance).astype(np.float64) + 1e-6

    x_edge = np.zeros((height, width), np.float64)
    x_edge[:, :-1] = weight(lab[:, 1:] - lab[:, :-1])
    y_edge = weight(lab[1:] - lab[:-1])
    degree = x_edge.copy()
    degree[:, 1:] += x_edge[:, :-1]
    degree[:-1] += y_edge
    degree[1:] += y_edge
    horizontal = -x_edge.ravel()[:-1]
    vertical = -y_edge.ravel()
    return diags((vertical, horizontal, degree.ravel(), horizontal, vertical),
                 (-width, -1, 0, 1, width), format="csr")


def random_walker(laplacian, markers):
    # Grady's Dirichlet problem. A pixel is foreground when it is more likely
    # to reach a foreground seed than any background seed in a random walk.
    flat = markers.ravel()
    unknown = flat == 0
    foreground = flat == 2
    rhs = -(laplacian @ foreground.astype(np.float64))[unknown]
    system = laplacian[unknown, :][:, unknown]
    probability = spsolve(system, rhs, permc_spec="MMD_AT_PLUS_A")
    if not np.isfinite(probability).all():
        raise ValueError("Non-finite foreground probability in Random Walker")
    foreground[unknown] = probability >= .5
    return foreground.reshape(markers.shape)


def score(mask, target):
    tp = int(np.count_nonzero(mask & target))
    expected = int(np.count_nonzero(target))
    predicted = int(mask.sum())
    return dict(intersection=tp, predicted=predicted, reference=expected,
                iou=tp / (expected + predicted - tp), dice=2 * tp / (expected + predicted))


def evaluate_case(path, bgr, graph, group_reference, index, obj, budget):
    target, points, signs = obj.tensors(budget, False)
    if sum(signs) != (1 if budget == 1 else 2):
        raise ValueError(f"Unexpected positive/negative click budget for {path} target {index}")
    markers = seed_markers(target.shape, points, signs)
    predictions = {"grabcut": grabcut(bgr, markers, points, signs),
                   "random_walker": random_walker(graph, markers)}
    row = dict(image=path.as_posix(), target=index, label=obj.name, clicks=budget, points=points, signs=signs)
    for name, prediction in predictions.items():
        if not all(int(prediction[y, x]) == sign for (x, y), sign in zip(points, signs)):
            raise RuntimeError(f"Lost a hard seed for {name} on {path}")
        row[name] = dict(instance=score(prediction, target.astype(bool)),
                         same_class=score(prediction, group_reference))
    return row


def summary(rows):
    result = {}
    for budget in (1, 3):
        group = [row for row in rows if row["clicks"] == budget]
        result[str(budget)] = methods = {}
        for name in METHODS:
            methods[name] = {}
            for reference in ("instance", "same_class"):
                by_class = defaultdict(list)
                for row in group:
                    by_class[row["label"]].append(row[name][reference]["iou"])
                means = {label: float(np.mean(scores)) for label, scores in sorted(by_class.items())}
                methods[name][reference] = dict(
                    mean_iou=float(np.mean([r[name][reference]["iou"] for r in group])),
                    mean_dice=float(np.mean([r[name][reference]["dice"] for r in group])),
                    class_macro_iou=float(np.mean(list(means.values()))), iou_by_class=means)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("workers must be positive")
    cv2.setNumThreads(1)
    sources = [Path(__file__), Path("training/evaluate_mural_negative_clicks.py"),
               Path("training/finetune_mural.py")]
    hashes = {s.name: file_digest(s) for s in sources}
    groups, inputs, manifest, tile_count = cases("building_b")
    jobs, rows = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for path, entries in sorted(groups.items()):
            bgr = cv2.imread(str(path))
            graph = pixel_laplacian(bgr)
            labels = {}
            for _, obj in entries:
                reference = labels.setdefault(obj.name, np.zeros(bgr.shape[:2], bool))
                height, width = obj.mask.shape
                reference[obj.y:obj.y+height, obj.x:obj.x+width] |= obj.mask.astype(bool)
            for index, obj in entries:
                for budget in (1, 3):
                    jobs.append(pool.submit(evaluate_case, path, bgr, graph, labels[obj.name], index, obj, budget))
        for i, future in enumerate(as_completed(jobs), 1):
            rows.append(future.result())
            if i % 12 == 0:
                print(f"Scored {i}/{len(jobs)} fixed prompts", flush=True)
    rows.sort(key=lambda r: (r["image"], r["target"], r["clicks"]))
    if hashes != {s.name: file_digest(s) for s in sources}:
        raise RuntimeError("Source changed during evaluation")
    report = dict(
        cohort="building_b_fixed_03", source_tiles=tile_count, positive_tiles=len(groups),
        instances=len(rows)//2, classes=dict(Counter(r["label"] for r in rows if r["clicks"] == 1)),
        protocol="Every annotated instance, same reference-generated 1 positive or 2 positive + 1 negative "
                 "coordinates for all methods, from scratch, no prior mask, true bounding box or other annotations "
                 "supplied to segmentation. Healthy tiles have no instance to prompt. Both classical methods "
                 "operate at native image resolution; a 1px border supplies an image-derived background prior. "
                 "Foreground click disks override the border. Nearest point wins where the disks overlap. "
                 "Scores are averaged equally over instances unless class_macro is named. Each same_class "
                 "score uses the union of all annotations of that class on the same tile, one trial per target.",
        parameters=dict(seed_radius="max(1, round(short_edge / 200)) pixels",
                        grabcut_probable_foreground_initialization="capsule through positives, short_edge / 8 radius",
                        grabcut_iterations=GRABCUT_ITERATIONS, grabcut_rng_seed=RNG_SEED,
                        random_walker_beta=RANDOM_WALKER_BETA, random_walker_edge_weight=
                        "exp(-beta * squared Euclidean distance in OpenCV byte Lab / 255) + 1e-6",
                        random_walker_connectivity=4, random_walker_threshold=.5),
        library_versions=dict(opencv=cv2.__version__, scipy=scipy.__version__, numpy=np.__version__),
        manifest_sha256=file_digest(manifest), source_sha256=inputs, code_sha256=hashes,
        summary=summary(rows), cases=rows)
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "building_b.json", report)


if __name__ == "__main__":
    main()
