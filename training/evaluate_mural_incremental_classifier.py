"""Measure the deployed incremental classification head without correction lookup."""

import contextlib
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
import torch

from mural_app import SAM2MuralApp
from mural_classifier_adaptation import recipe_id
from mural_classifier_memory import CorrectionMemory, image_key, region_key
from training.evaluate_mural import file_digest
from training.evaluate_mural_online_feedback import (
    CHECKPOINT, ROOT, correction_sample, mask_for, online_code_hashes, overlap_groups, read,
)
from training.evaluate_west_classifier import LABELS, metrics
from training.evaluate_west_pilot import PILOT, load_tiles
from training.finetune_mural import write_json
from training.prepare_external_repeat import PACKET


OUTPUT = ROOT / "incremental_classifier" / "parameter_only_replay.json"


def application(db_path, stack, *, train):
    app = SAM2MuralApp.__new__(SAM2MuralApp)
    app.cls_device = "cuda" if torch.cuda.is_available() else "cpu"
    app.incremental_training = train
    app.correction_memory = CorrectionMemory(db_path) if train else None
    if app.correction_memory is not None:
        stack.callback(app.correction_memory.close)
    with contextlib.redirect_stdout(io.StringIO()):
        if not app._load_disease_classifier(CHECKPOINT):
            raise RuntimeError("Frozen five-class checkpoint could not be opened")
    return app


def model_only(app, rgb, mask, source):
    app.original_image = rgb
    app.classifier_image_key = source
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        output = app.auto_predict_disease_type(mask, use_correction_memory=False)
    if output is None or "增量模型暂时不可用" in log.getvalue():
        raise RuntimeError(f"Parameter-only GUI inference failed: {log.getvalue()}")
    return output


def head_state(app):
    head = app.classifier_head
    return dict(revision=app.classifier_head_revision, examples=head.count if head else 0,
                head_sha256=hashlib.sha256(head.to_bytes()).hexdigest() if head else None)


def run_cohort(packet, temporary, frozen):
    is_west = packet == PILOT
    archived_path = ROOT / ("west_paired_replay.json" if is_west else "inputs/paired_geometry.json")
    archived = read(archived_path)
    old_files = archived["images"] if is_west else archived["reference"]
    tiles, files = load_tiles(packet)
    if files != old_files:
        raise ValueError(f"Changed source labels or images in {packet}")
    if is_west:
        prior = {(r["image"], tuple(r["shape_indices"])): r["default_no_feedback"]
                 for r in archived["cases"] if r["source"] == "manual"}
    else:
        prior = {(r["image"], r["target"]): r["reference"] for r in archived["instances"]}
    blocks = overlap_groups(packet / "tiles.csv")
    seen_regions, rows, history = set(), [], []
    database = temporary / f"{packet.name}.sqlite3"
    with contextlib.ExitStack() as stack:
        active = application(database, stack, train=True)
        active._refresh_classifier_head()
        for block, names in enumerate(blocks, 1):
            before = head_state(active)
            pending, observed = [], set()
            for name in names:
                path = packet / "Images" / name
                rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
                source = image_key(rgb)
                for target, (shape_ids, obj) in enumerate(tiles[path], 1):
                    mask = mask_for(obj, rgb.shape[:2])
                    sample = region_key(rgb, mask)
                    if sample in seen_regions or sample in observed:
                        raise ValueError("Repeated region in the unseen-lesion replay")
                    observed.add(sample)
                    baseline, score0 = model_only(frozen, rgb, mask, source)
                    if baseline != prior[name, tuple(shape_ids) if is_west else target]:
                        raise ValueError(f"Baseline drift at {name}, {target}")
                    adapted, score1 = model_only(active, rgb, mask, source)
                    truth = LABELS[obj.name]
                    rows.append(dict(block=block, image=name, target=target, truth=truth,
                                     prior_corrections=before["examples"], baseline=baseline,
                                     trained=adapted, baseline_score=score0, trained_score=score1))
                    if adapted != truth:
                        pending.append((rgb, mask, truth, source))
            if head_state(active) != before:
                raise ValueError("Scoring changed the model before this block was revealed")
            seen_regions.update(observed)
            with contextlib.redirect_stdout(io.StringIO()):
                for rgb, mask, truth, source in pending:
                    if not active._learn_classifier_region(rgb, mask, truth, source):
                        raise RuntimeError("New explicit correction failed to enter training")
                active._refresh_classifier_head()
            after = head_state(active)
            if (after["examples"] - before["examples"] != len(pending) or
                    (bool(pending) != (after["head_sha256"] != before["head_sha256"]))):
                raise ValueError("Trained head and correction counts do not match")
            history.append(dict(block=block, images=names, learned_after_scoring=len(pending),
                                before=before, after=after))
    if len(rows) != len(prior):
        raise ValueError("Some reference instances did not receive predictions")
    helped = sum(r["trained"] == r["truth"] != r["baseline"] for r in rows)
    harmed = sum(r["baseline"] == r["truth"] != r["trained"] for r in rows)
    changed = sum(r["baseline"] != r["trained"] for r in rows)
    rescored = sum(r["baseline"] == r["trained"] and abs(r["baseline_score"] - r["trained_score"]) > 1e-5
                   for r in rows)
    return dict(tiles=len(tiles), instances=len(rows), manifest_sha256=file_digest(packet / "tiles.csv"),
                frozen_reference_sha256=file_digest(archived_path), helped=helped, harmed=harmed,
                changed_labels=changed, changed_both_wrong=changed-helped-harmed,
                same_class_but_score_changed_more_than_1e_5=rescored,
                corrected_for_training=sum(h["learned_after_scoring"] for h in history),
                metrics={key: metrics(rows, key) for key in ("baseline", "trained")}, blocks=history, cases=rows)


def archived_probe(directory):
    rgb, mask, record = correction_sample()
    source = image_key(rgb)
    human = record["user_corrected_to"]
    database = directory / "actual-correction.sqlite3"
    with contextlib.ExitStack() as stack:
        app = application(database, stack, train=True)
        first, before_score = model_only(app, rgb, mask, source)
        if first != record["current"]["predictions"]["no_feedback"]:
            raise ValueError("Historical crop baseline changed")
        crop, _ = app._classifier_crop(rgb, mask)
        _, embedding = app._classifier_forward(crop, with_embedding=True)
        with contextlib.redirect_stdout(io.StringIO()):
            assert app._learn_classifier_region(rgb, mask, human, source)
            app._refresh_classifier_head()
        second, after_score = model_only(app, rgb, mask, source)
        state = head_state(app)
        shift = np.asarray(app.classifier_head.delta(embedding)).reshape(-1)
        names = [app.idx_to_class[i] for i in range(len(shift))]
        gain = float(shift[names.index(human)] - shift[names.index(first)])
        if first == human or gain <= 0 or state["examples"] != 1:
            raise ValueError("No target-directed change in the fitted logits")
    with contextlib.ExitStack() as stack:
        reopened = application(database, stack, train=True)
        label, score = model_only(reopened, rgb, mask, source)
        if head_state(reopened) != state or (label, score) != (second, after_score):
            raise ValueError("Reopening the model did not reproduce the trained state")
    return dict(manual_class=human, before=first, after=second, before_score_of_winner=before_score,
                after_score_of_winner=after_score, target_minus_original_logit_margin_gain=gain,
                logit_delta_by_class=dict(zip(names, map(float, shift))), state_after_reopen=state)


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    code_files = (Path("mural_classifier_adaptation.py"), Path("mural_classifier_online.py"),
                  Path(__file__).relative_to(Path.cwd()))
    hashes = online_code_hashes(*code_files)
    original = file_digest(CHECKPOINT)
    with TemporaryDirectory(prefix="mural_parameter_only_") as directory, contextlib.ExitStack() as stack:
        root = Path(directory)
        frozen = application(None, stack, train=False)
        blocked = stack.enter_context(patch.object(CorrectionMemory, "predict",
                                    side_effect=AssertionError("Correction lookup is disabled for every prediction")))
        cohorts = {name: run_cohort(packet, root, frozen)
                   for name, packet in (("west_12", PILOT), ("building_b_16", PACKET))}
        probe = archived_probe(root)
        blocked.assert_not_called()
    if hashes != online_code_hashes(*code_files) or original != file_digest(CHECKPOINT):
        raise RuntimeError("Evaluated source or frozen checkpoint changed during the run")
    report = dict(protocol="Parameter-only GUI inference, no exact/overlap/neighbor lookup; asserted zero calls. "
                  "Same frozen five-class checkpoint, shape prior and first-reader contours on both arms. "
                  "Separate empty training database per cohort. Predict every lesion on an entire spatial block "
                  "before revealing its labels. Only then train on its errors. Block order fixed before scoring, "
                  "alphabetical by first filename after merging spatial overlaps. These labels simulate corrections "
                  "and the result depends on the sequence and the two sampled buildings.",
                  code_sha256=hashes, frozen_checkpoint_sha256=original, training_recipe=recipe_id(original), cohorts=cohorts,
                  archived_real_correction=probe)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT, report)
    for name, result in cohorts.items():
        print(name, result["metrics"]["baseline"]["correct"], result["metrics"]["trained"]["correct"],
              "helped", result["helped"], "harmed", result["harmed"], flush=True)


if __name__ == "__main__":
    main()
