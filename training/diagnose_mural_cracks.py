"""Trace seed-42 zero-click crack localization on building B through two output stages."""

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from training.evaluate_auto_workflow import Region, match, write_csv
from training.evaluate_external_repeat import PACKET, RESULTS, SavedMask, inputs, read, save, validate_run
from training.evaluate_mural import file_digest
from training.evaluate_west_pilot import load_tiles
from training.paired_mural_multiseed import read_csv


OUT = Path('train_logs/mural_error_analysis/cracks')
ARCHIVE = Path('train_logs/mural_multiseed_v1/evaluation')
FIRST = Path('mural_dataset_external/141122-0144')
STAGES = ('unet', 'sam-proposals')


def category(intersection, coverage, best_iou):
    if not intersection:
        return 'zero_overlap'
    if best_iou >= .5:
        return 'component_iou_at_least_50'
    if coverage < .1:
        return 'under_10pct_covered'
    if coverage < .5:
        return '10_to_under_50pct_covered'
    return 'at_least_50pct_covered_but_low_iou'


def stage_measurements(image, entries, binary, score):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    intersections = np.zeros((len(entries), n - 1), np.int64)
    target_areas = []
    for i, (_, ref) in enumerate(entries):
        pixels = ref.mask.astype(bool)
        h, w = pixels.shape
        local = labels[ref.y:ref.y+h, ref.x:ref.x+w][pixels]
        target_areas.append(int(pixels.sum()))
        intersections[i] = np.bincount(local, minlength=n)[1:]
    unions = areas[None, :] + np.array(target_areas, dtype=int)[:, None] - intersections
    ious = intersections / unions
    matched = {t:match(ious, t / 100) for t in (50, 70)}
    counts = dict(targets=len(entries), predictions=n-1, pred_pixels=int(binary.sum()),
                  tp50=len(matched[50]), tp70=len(matched[70]))
    if any(int(score[key]) != v for key, v in counts.items()):
        raise ValueError(f'Native components or one-to-one matches differ from frozen tile score on {image}')

    rows = {}
    for i, (_, ref) in enumerate(entries):
        if ref.name != 'crack':
            continue
        overlaps = intersections[i]
        hit = int(overlaps.sum())
        coverage = hit / target_areas[i]
        best = int(ious[i].argmax()) if hit else None
        best_iou = float(ious[i, best]) if hit else 0.
        row = dict(intersection_px=hit, union_coverage=coverage, touching_components=int((overlaps > 0).sum()),
                   best_iou=best_iou, best_component_id=best+1 if hit else None,
                   best_component_area_px=int(areas[best]) if hit else 0,
                   best_component_recall=float(overlaps[best] / target_areas[i]) if hit else 0.,
                   best_component_precision=float(overlaps[best] / areas[best]) if hit else None,
                   best_component_other_targets=int((intersections[:, best] > 0).sum()-1) if hit else None,
                   matched_50=i in matched[50], matched_70=i in matched[70],
                   coverage_category=category(hit, coverage, best_iou))
        rows[i] = row
    return rows


def render_case(image, ref, masks, heading, measured):
    # Keep native-pixel geometry until the same crop of all three overlays is created.
    gt = np.zeros(image.shape[:2], np.uint8)
    h, w = ref.mask.shape
    gt[ref.y:ref.y+h, ref.x:ref.x+w] = ref.mask.astype(bool)
    y0, x0 = max(0, ref.y-30), max(0, ref.x-30)
    ys = slice(y0, min(image.shape[0], ref.y+h+30))
    xs = slice(x0, min(image.shape[1], ref.x+w+30))
    raw = image[ys, xs]
    truth = gt[ys, xs]
    contours, _ = cv2.findContours(truth, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    canvas = Image.new('RGB', (1200, 240), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 2), heading, fill='black')
    for column, method in enumerate((None, *STAGES)):
        view = raw.copy()
        if method:
            mask = masks[method][ys, xs]
            view[mask] = (.55 * view[mask] + .45 * np.array([235, 62, 176])).astype(np.uint8)
        cv2.drawContours(view, contours, -1, (47, 255, 84), 1)
        label = 'Image + reference (green)'
        if method:
            row = measured[method]
            label = f'{method} (magenta)  cover={row["union_coverage"]:.3f}  IoU={row["best_iou"]:.3f}'
        draw.text((column*400+6, 21), label, fill='black')
        display = Image.fromarray(view)
        scale = min(392 / display.width, 192 / display.height)
        display = display.resize((max(1,round(display.width*scale)), max(1,round(display.height*scale))),
                                 Image.Resampling.NEAREST)
        canvas.paste(display, (column*400+(400-display.width)//2, 43+(192-display.height)//2))
    return canvas


def frozen_batch(digests):
    manifest = inputs()
    tiles, annotations = load_tiles(PACKET)
    selection_path = RESULTS / 'selection.json'
    selection = read(selection_path)
    digests[selection_path.as_posix()] = file_digest(selection_path)
    tile_file = RESULTS / 'per_tile.csv'
    digests[tile_file.as_posix()] = file_digest(tile_file)
    by_tile = {(r['method'],Path(r['image']).name):r for r in read_csv(tile_file) if r['seed']=='42'}
    roots = {m: RESULTS/m/'seed_42' for m in STAGES}
    for method, directory in roots.items():
        path = directory/'freeze.json'
        sha = file_digest(path)
        if selection['runs'][f'{method}/42'] != sha:
            raise ValueError(f'Unexpected freeze record {path}')
        validate_run(directory, manifest)
        reference_score = directory/'scored.json'
        if read(reference_score)['reference_digests'] != annotations:
            raise ValueError(f'Changed manual reference: {reference_score}')
        digests[path.as_posix()] = sha
        digests[reference_score.as_posix()] = file_digest(reference_score)
    rows, cards, counts = [], [], []
    for path, entries in tiles.items():
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        masks = {m:SavedMask(root/path.name).predict(rgb) for m, root in roots.items()}
        stages = {m:stage_measurements(path, entries, mask, by_tile[m,path.name]) for m,mask in masks.items()}
        crack_count = len(stages['unet'])
        counts.append(dict(cohort='prospective_16', image=path.name, all_targets=len(entries), cracks=crack_count))
        for i in stages['unet']:
            ids, ref = entries[i]
            record = dict(cohort='prospective_16', image=path.name, target=i+1, shape_ids=','.join(map(str,ids)),
                          reference_area_px=int(ref.mask.astype(bool).sum()))
            both = {m:values[i] for m,values in stages.items()}
            for m, values in both.items():
                record.update({f'{m}_{k}':v for k,v in values.items()})
            cards.append(render_case(rgb, ref, masks, f'{path.name}   target {i+1}, reference area {record["reference_area_px"]} px', both))
            rows.append(record)
    if cards:
        sheet = Image.new('RGB', (1200, len(cards)*240), 'white')
        for i, card in enumerate(cards):
            sheet.paste(card,(0,i*240))
        sheet.save(OUT/'prospective_crack_regions.png')
    return rows, counts


def archived_batch(digests):
    tiles, refs = load_tiles(FIRST)
    indexed = {}
    for method in STAGES:
        report = ARCHIVE/method/'seed_42/141122-0144.json'
        snapshot = read(report)
        if snapshot['metadata']['images'] != refs:
            raise ValueError(f'Changed first-batch annotation: {report}')
        path, = [Path(k) for k in snapshot['seed42_archive_sha256'] if Path(k).name=='instances.json']
        sha = file_digest(path)
        if sha != snapshot['seed42_archive_sha256'][str(path)]:
            raise ValueError(f'Changed archival scores: {path}')
        digests[report.as_posix()] = file_digest(report)
        digests[path.as_posix()] = sha
        indexed[method] = {(Path(r['image']).name, r['target']):r for r in read(path) if r['label']=='crack'}
    rows, counts = [], []
    for path, entries in tiles.items():
        counts.append(dict(cohort='first_8', image=path.name, all_targets=len(entries),
                           cracks=sum(ref.name=='crack' for _,ref in entries)))
        for i, (ids, ref) in enumerate(entries,1):
            if ref.name != 'crack':
                continue
            row = dict(cohort='first_8', image=path.name,target=i,shape_ids=','.join(map(str,ids)),
                       reference_area_px=int(ref.mask.astype(bool).sum()))
            for m in STAGES:
                result = indexed[m][path.name,i]
                if result['annotation_shape_indices'] != ids or result['gt_pixels'] != row['reference_area_px']:
                    raise ValueError(f'Archive target differs: {path.name}/{i}')
                row.update({f'{m}_best_iou':result['best_auto_iou'],
                            f'{m}_matched_50':result['auto_50'] is not None, f'{m}_matched_70':result['auto_70'] is not None})
            rows.append(row)
    return rows, counts


def east_training_support(digests):
    """Measure annotated footprint overlap after placing eastern crops back on the mosaic."""
    split = Path('train_logs/mural_decoder_v1/decoder/split.json')
    digests[split.as_posix()] = file_digest(split)
    by_split = defaultdict(list)
    for tile in read(split):
        if tile['split'] == 'buffer':
            continue
        ann = Path(tile['annotation'])
        reference = read(ann)
        groups = defaultdict(list)
        for i, shape in enumerate(reference['shapes'], 1):
            if shape['label'] == 'crack':
                group = shape.get('group_id')
                groups[('polygon', i) if group is None else ('group', group)].append((i,shape))
        if not groups:
            continue
        digests[ann.as_posix()] = file_digest(ann)
        width, height = reference['imageWidth'], reference['imageHeight']
        x, y = tile['xy']
        for shapes in groups.values():
            mask = np.zeros((height,width),np.uint8)
            for _, shape in shapes:
                cv2.fillPoly(mask, [np.rint(shape['points']).astype(np.int32)], 1)
            region = Region.from_full_mask(mask)
            region.x += x
            region.y += y
            name = Path(tile['image']).name
            indices = ','.join(str(i) for i,_ in shapes)
            by_split[tile['split']].append((name, f'{name}#{indices}', (x,y,x+width,y+height), region))
    summary, overlaps = {}, []
    for fold, instances in by_split.items():
        tile_pairs = set()
        connected = {key:{key} for _,key,_,_ in instances}
        linked_pairs = 0
        for (tile_a, key_a, box_a, a), (tile_b, key_b, box_b, b) in combinations(instances, 2):
            if tile_a == tile_b:
                continue
            if min(box_a[2],box_b[2]) <= max(box_a[0],box_b[0]) or min(box_a[3],box_b[3]) <= max(box_a[1],box_b[1]):
                continue
            tile_pairs.add(tuple(sorted((tile_a,tile_b))))
            x, y = max(a.x,b.x), max(a.y,b.y)
            right = min(a.x+a.mask.shape[1],b.x+b.mask.shape[1])
            bottom = min(a.y+a.mask.shape[0],b.y+b.mask.shape[0])
            if right <= x or bottom <= y:
                continue
            hit = int(np.count_nonzero(a.mask[y-a.y:bottom-a.y,x-a.x:right-a.x] &
                                       b.mask[y-b.y:bottom-b.y,x-b.x:right-b.x]))
            if hit == 0:
                continue
            frac = hit/min(a.area,b.area)
            overlaps.append(dict(split=fold, a=key_a, b=key_b, intersection_px=hit, area_a=a.area,
                                 area_b=b.area, overlap_fraction_of_smaller=frac, iou=hit/(a.area+b.area-hit)))
            if frac >= .5:
                linked_pairs += 1
                merged = connected[key_a] | connected[key_b]
                for key in merged:
                    connected[key] = merged
        sizes = Counter(tile for tile,_,_,_ in instances)
        clusters = sorted({tuple(sorted(group)) for group in connected.values()})
        summary[fold] = dict(tile_instances=len(instances), positive_tiles=len(sizes), instances_per_tile=sizes,
                             positive_tile_pairs_with_overlapping_crops=len(tile_pairs),
                             cross_tile_pairs_meeting_50pct_smaller_coverage=linked_pairs,
                             overlap_groups_at_50pct=len(clusters), grouped_records=clusters)
    write_csv(OUT/'east_overlapping_annotations.csv',overlaps)
    return summary


def main():
    cv2.setNumThreads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    digests = {}
    native, new_tiles = frozen_batch(digests)
    archived, old_tiles = archived_batch(digests)
    targets = native + archived
    by_image = defaultdict(list)
    summary = {}
    for row in targets:
        by_image[row['cohort'],row['image']].append(row)
        row['delta_best_iou'] = row['sam-proposals_best_iou'] - row['unet_best_iou']
    for tile in new_tiles+old_tiles:
        population = by_image[tile['cohort'],tile['image']]
        for method in STAGES:
            tile[f'{method}_matched50'] = sum(r[f'{method}_matched_50'] for r in population)
            tile[f'{method}_matched70'] = sum(r[f'{method}_matched_70'] for r in population)
    for name, group, tile_rows in [('prospective_16',native,new_tiles),('first_8',archived,old_tiles)]:
        s = dict(tiles=len(tile_rows),crack_positive_tiles=sum(t['cracks']>0 for t in tile_rows),
                 cracks=len(group), transitions={})
        for method in STAGES:
            ious = [r[f'{method}_best_iou'] for r in group]
            stats = dict(median_best_component_iou=float(np.median(ious)), maximum_best_component_iou=max(ious),
                         zero_overlap=sum(v==0 for v in ious))
            if name=='prospective_16':
                stats['coverage_categories'] = dict(Counter(r[f'{method}_coverage_category'] for r in group))
                stats['median_union_coverage'] = float(np.median([r[f'{method}_union_coverage'] for r in group]))
            s[method]=stats
        for threshold in (50,70):
            table = Counter((r[f'unet_matched_{threshold}'],r[f'sam-proposals_matched_{threshold}']) for r in group)
            s['transitions'][threshold] = dict(gained=table[False,True],lost=table[True,False],
                                               both=table[True,True],neither=table[False,False])
        summary[name]=s
    write_csv(OUT/'per_target.csv', targets)
    write_csv(OUT/'per_tile.csv', new_tiles+old_tiles)
    support = east_training_support(digests)
    save(OUT/'summary.json', dict(cohorts=summary, east_annotated_support=support, source_sha256=digests,
         protocol='Deployed seed 42. Building B prospective 16 uses pre-label native predictions and the scored references. '
                  'Native pixels, all 8-connected components; coverage is fraction of crack pixels hit by their union. '
                  'Best IoU uses any single component. Other targets records any nonzero pixel overlap of that component '
                  'with another annotation; this alone is not proof of a semantic merge. Match thresholds use all '
                  'classes with one-to-one matching. Coverage bands (0, >0 to <10%, 10% to <50%, >=50%) are descriptive. '
                  'First 8 uses the previously archived instance IoUs and one-to-one matches; pixel coverage unavailable. '
                  'Components are binary for any damage; incidental overlap does not imply crack recognition. '
                  'East split training support groups use transitive overlap between different crops on the registered mosaic, '
                  'at least 50% of the smaller reference area, within splits. Group counts are descriptive, not '
                  'verified counts of distinct physical cracks, and cannot identify disjoint fragments of the same crack.'))
    print({name:data['transitions'] for name,data in summary.items()})


if __name__ == '__main__':
    main()
