"""Trace frozen seed-42 automatic components against building B's 16 reference tiles."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from training.evaluate_auto_workflow import Region, iou_matrix, match, write_csv
from training.evaluate_external_repeat import RESULTS, inputs, read, save, validate_run
from training.evaluate_mural import file_digest
from training.evaluate_west_pilot import load_tiles
from training.prepare_external_repeat import PACKET


OUT = Path('train_logs/mural_error_analysis/candidates')
METHODS = ('unet', 'sam-proposals')


def component_map(path, shape):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != shape or not np.isin(image, [0, 255]).all():
        raise ValueError(f'Invalid saved binary mask: {path}')
    _, labels, stats, _ = cv2.connectedComponentsWithStats(image, connectivity=8)
    regions = []
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        regions.append(Region(int(x), int(y), labels[y:y+h, x:x+w] == i, int(area)))
    return labels, regions


def links(unet_labels, sam_labels, unet_regions, sam_regions):
    """Observed overlaps and positive prompt locations on the two final binary maps."""
    both = (unet_labels > 0) & (sam_labels > 0)
    pairs, pixels = np.unique(np.column_stack((unet_labels[both], sam_labels[both])), axis=0, return_counts=True)
    downstream, upstream = defaultdict(list), defaultdict(list)
    for (initial, final), count in zip(pairs, pixels):
        downstream[int(initial)].append((int(final), int(count)))
        upstream[int(final)].append((int(initial), int(count)))
    seeds = defaultdict(list)
    for cid, r in enumerate(unet_regions, 1):
        depth = cv2.distanceTransform(np.pad(r.mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        dy, dx = np.unravel_index(depth.argmax(), depth.shape)
        seeds[int(sam_labels[r.y+dy, r.x+dx])].append(cid)
    if 0 in seeds or len(downstream) != len(unet_regions):
        raise ValueError('A retained positive prompt is missing from the frozen SAM union')
    topology = dict(unet_components=len(unet_regions), sam_components=len(sam_regions),
                    unet_touching_multiple_sam=sum(len(v) > 1 for v in downstream.values()),
                    sam_touching_multiple_unet=sum(len(v) > 1 for v in upstream.values()),
                    sam_disjoint_from_unet=len(sam_regions)-len(upstream),
                    sam_without_any_prompt=len(sam_regions)-len(seeds))
    return (downstream, upstream), seeds, topology


def component_rows(image, method, regions, labels, gt, targets, adjacent, prompts):
    overlaps = np.bincount(labels[gt], minlength=len(regions)+1)
    scores = iou_matrix(targets, regions)
    matches = {j: i for i, j in match(scores, .50).items()}
    rows = []
    for j, region in enumerate(regions):
        cid = j+1
        best = float(scores[:, j].max(initial=0))
        nref = int(overlaps[cid])
        if j in matches:
            status = 'matched_50'
        elif not nref:
            status = 'outside_all_references'
        elif best < .50:
            status = 'overlaps_below_50'
        else:
            status = 'eligible_unmatched'
        neighbors = adjacent.get(cid, [])
        sources = prompts.get(cid, []) if method == METHODS[1] else []
        row = dict(image=image, method=method, component=cid, x=region.x, y=region.y, area=region.area,
                   reference_pixels=nref, fp_pixels=region.area-nref, best_iou=best, status=status,
                   matched_reference=matches[j]+1 if j in matches else None,
                   opposite_stage_overlaps=len(neighbors), opposite_stage_ids=" ".join(str(n) for n, _ in neighbors),
                   opposite_stage_intersection_pixels=" ".join(str(count) for _, count in neighbors),
                   positive_prompts=len(sources) if method == METHODS[1] else None,
                   positive_prompt_source_ids=" ".join(map(str, sources)))
        rows.append(row)
    return rows


def size_band(area):
    if area == 1:
        return '1'
    if area < 16:
        return '2-15'
    if area < 64:
        return '16-63'
    if area < 1024:
        return '64-1023'
    return '1024+'


def summarize(rows):
    summary = Counter(components=0, matched_50=0, outside_all_references=0, overlaps_below_50=0,
                      eligible_unmatched=0, pred_pixels=0, overlap_pixels=0, fp_pixels=0,
                      smaller_than_64=0, fp_pixels_from_smaller_than_64=0,
                      off_reference_smaller_than_64=0, matched_smaller_than_64=0)
    for r in rows:
        summary.update([r['status']])
        summary.update(components=1, pred_pixels=r['area'], overlap_pixels=r['reference_pixels'], fp_pixels=r['fp_pixels'])
        if r['area'] < 64:
            summary.update(smaller_than_64=1, fp_pixels_from_smaller_than_64=r['fp_pixels'],
                           off_reference_smaller_than_64=int(r['status'] == 'outside_all_references'),
                           matched_smaller_than_64=int(r['status'] == 'matched_50'))
    return dict(summary)


def main():
    cv2.setNumThreads(2)
    manifest = inputs()
    locked = read(RESULTS/'selection.json')
    tiles, references = load_tiles(PACKET)
    dirs = {m: RESULTS/m/'seed_42' for m in METHODS}
    for method, directory in dirs.items():
        validate_run(directory, manifest)
        if (locked['runs'][f'{method}/42'] != file_digest(directory/'freeze.json')
                or read(directory/'scored.json')['reference_digests'] != references):
            raise ValueError(f'Frozen inputs or reference differ for {method}')
    with (RESULTS/'per_tile.csv').open(encoding='utf-8-sig', newline='') as stream:
        official = {(r['method'], Path(r['image']).name):r for r in csv.DictReader(stream) if r['seed'] == '42'}
    wall = {r['filename']: Path(r['source']).stem for r in manifest}
    detail, tile_summary, pixel_flows = [], [], []
    for path, entries in tiles.items():
        name = path.name
        shape = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).shape
        gt = np.zeros(shape, dtype=bool)
        targets = []
        for _, sample in entries:
            target = Region(sample.x, sample.y, sample.mask.astype(bool), int(sample.mask.sum()))
            target.paste(gt)
            targets.append(target)
        (ua, ur), (sa, sr) = [component_map(directory/name, shape) for directory in dirs.values()]
        adjacency, prompts, topo = links(ua, sa, ur, sr)
        unet, sam = ua > 0, sa > 0
        for transition, pixels in [('retained', unet & sam), ('introduced', ~unet & sam), ('removed', unet & ~sam)]:
            topo[transition+'_on_reference'] = int(np.count_nonzero(pixels & gt))
            topo[transition+'_off_reference'] = int(np.count_nonzero(pixels & ~gt))
        pixel_flows.append(dict(image=name, wall=wall[name], **topo))
        for method, regions, labels, adjacent in zip(METHODS, (ur,sr), (ua,sa), adjacency):
            rows = component_rows(name, method, regions, labels, gt, targets, adjacent, prompts)
            detail.extend(rows)
            stats = summarize(rows)
            check = official[method, name]
            metrics = ('components','matched_50','pred_pixels','overlap_pixels')
            src = ('predictions','tp50','pred_pixels','intersection')
            if tuple(stats[k] for k in metrics) != tuple(int(check[k]) for k in src):
                raise ValueError(f'Component results differ from the frozen score: {name}/{method}')
            tile_summary.append(dict(image=name, wall=wall[name], method=method, reference_instances=len(entries), **stats))
    grouped = []
    by_sizes = []
    for method in METHODS:
        method_rows = [r for r in detail if r['method']==method]
        for w in ('all', *sorted(set(wall.values()))):
            rows = [r for r in method_rows if w == 'all' or wall[r['image']] == w]
            grouped.append(dict(method=method, wall=w, **summarize(rows)))
        for band in ('1', '2-15', '16-63', '64-1023', '1024+'):
            rows = [r for r in method_rows if size_band(r['area']) == band]
            by_sizes.append(dict(method=method, band=band, **summarize(rows)))
    sam_rows = [r for r in detail if r['method'] == METHODS[1]]
    subsets = dict(no_unet_overlap=[r for r in sam_rows if not r['opposite_stage_overlaps']],
                   contains_any_positive_prompt=[r for r in sam_rows if r['positive_prompts']],
                   contains_no_positive_prompt=[r for r in sam_rows if not r['positive_prompts']])
    totals = {k:sum(r[k] for r in pixel_flows) for k in pixel_flows[0] if k not in ('image', 'wall')}
    if (totals['retained_off_reference'] + totals['introduced_off_reference'] != sum(r['fp_pixels'] for r in sam_rows)
            or totals['sam_without_any_prompt'] != len(subsets['contains_no_positive_prompt'])
            or totals['sam_disjoint_from_unet'] != len(subsets['no_unet_overlap'])):
        raise ValueError('Pixel changes or component associations fail to reconcile')
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT/'components.csv', detail)
    write_csv(OUT/'tiles.csv', tile_summary)
    write_csv(OUT/'pixel_changes.csv', pixel_flows)
    save(OUT/'summary.json', dict(packet=PACKET.as_posix(), seed=42, connectivity=8,
         protocol='Class-agnostic threshold 0.50, one-to-one count-maximizing matching. Overlaps are computed on native binary pixel maps. Opposite-stage overlap is spatial only; an island disjoint from every U-Net region has no identifiable generating prompt in the frozen union. Positive prompts are reconstructed from the U-Net distance transform used by SAMProposalSegmenter. The <64 pixel boundary comes from the prior area-filter experiment.',
         selection_sha256=file_digest(RESULTS/'selection.json'), scored_tiles_sha256=file_digest(RESULTS/'per_tile.csv'),
         diagnosis_implementation_sha256=file_digest(Path(__file__)), groups=grouped, areas=by_sizes,
         transitions=totals, final_subset={k:summarize(v) for k,v in subsets.items()}))
    print(f'{len(tiles)} tiles, {len(detail)} stage components; compared with frozen scores.')


if __name__ == '__main__':
    main()
