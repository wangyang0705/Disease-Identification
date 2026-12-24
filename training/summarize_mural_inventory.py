"""Rebuild the mural tile/instance inventory using the registered training and test manifests."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from training.mural_field_records import OUTPUT, load_record, record_path


ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / 'train_logs/mural_multiseed_v1'
WEST = ROOT / 'mural_dataset_west'
EXT = ROOT / 'mural_dataset_external'
SPLIT = ROOT / 'train_logs/mural_decoder_v1/decoder/split.json'
CLASSES = dict(water_stain='水渍', paint_peeling='颜料层脱落', plaster_peeling='地仗层脱落',
               mud_stain='泥渍', crack='裂隙')


def read_json(path):
    return json.loads(path.read_bytes())


@dataclass
class Tile:
    image: Path
    source: str
    xy: tuple
    groups: Counter | None  # None means no verified reference is available.
    polygons: int


def tile(image, source, xy, annotation, *, pending=False, negative=False):
    if not image.is_file() or not (ROOT / source).is_file():
        raise ValueError(f'Missing image or source for {image}')
    if not annotation.is_file():
        if pending or negative:
            return Tile(image, source, xy, None if pending else Counter(), 0)
        raise ValueError(f'Missing reference {annotation}')
    data = read_json(annotation)
    shapes = data['shapes']
    if (negative and shapes) or (not shapes and not negative and not data.get('flags', {}).get('reviewed_no_damage')):
        raise ValueError(f'Unverified/conflicting negative reference in {annotation}')
    groups = set()
    for index, shape in enumerate(shapes):
        if shape['label'] not in CLASSES or shape['shape_type'] != 'polygon' or len(shape['points']) < 3:
            raise ValueError(f'Unexpected class or geometry in {annotation}: shape {index}')
        group = shape.get('group_id')
        groups.add((shape['label'], ('polygon', index) if group is None else ('group', group)))
    return Tile(image, source, xy, Counter(label for label, _ in groups), len(shapes))


def read_manifest(batch):
    with (batch / 'tiles.csv').open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def completed_operator_review(row):
    record = record_path(OUTPUT, row['filename'])
    return record.is_file() and load_record(record, row)[0]['complete']


def batch_tiles(batch, *, pending=False, negative=False):
    results = []
    for row in read_manifest(batch):
        image = (batch if negative else batch / 'Images') / row['filename']
        if negative and row.get('review_status') != 'user_confirmed_no_damage':
            raise ValueError(f'Missing negative review for {image}')
        if row.get('sha256') and hashlib.sha256(image.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError(f'Image checksum mismatch for {image}')
        xy = (int(row['x0']), int(row['y0']))
        results.append(tile(image, row['source'], xy, image.with_suffix('.json'), pending=pending, negative=negative))
    return results


def east_tiles():
    registered = {row['image']: row for row in read_json(SPLIT.parent.parent / 'sources.json')}
    splits = defaultdict(list)
    for row in read_json(SPLIT):
        record = registered[row['image']]
        sources = [hit['source'] for hit in record['matches'] if hit['xy'] == row['xy']
                   and Path(hit['source']).name.startswith('140110-0045-JZ01-BH01')]
        if len(sources) != 1 or record['annotation'] != row['annotation']:
            raise ValueError(f'Unverified east-wall location for {row["image"]}')
        splits[row['split']].append(tile(ROOT / row['image'], sources[0], tuple(row['xy']), ROOT / row['annotation']))
    return splits


def inventory_row(stage, included, tiles, note):
    if len({(t.source, t.xy) for t in tiles}) != len(tiles):
        raise ValueError(f'Duplicate wall positions in {stage}')
    reviewed = [t for t in tiles if t.groups is not None]
    counts = sum((t.groups for t in reviewed), Counter())
    missing = len(tiles) - len(reviewed)
    # For partial batches the lesion totals and positive/negative counts describe the
    # labeled subset only; with zero labels they are blank rather than assumed zero.
    known = bool(reviewed)
    sources = {t.source for t in tiles}
    return {'实验部分': stage, '主分析计数': included, '建筑数': len({Path(s).name[:11] for s in sources}),
            '来源正射拼接图数': len(sources), '图块数': len(tiles), '已标注或核实图块': len(reviewed),
            '待标图块': missing, '已核实阳性图块': sum(bool(t.groups) for t in reviewed) if known else '',
            '已核实阴性图块': sum(not t.groups for t in reviewed) if known else '',
            '已知病害实例数': sum(counts.values()) if known else '',
            '已知多边形数': sum(t.polygons for t in reviewed) if known else '',
            **{name: counts[label] if known else '' for label, name in CLASSES.items()},
            '说明': note}


def main():
    east = east_tiles()
    rows, primary = [], []

    def add(name, tiles, note, included='是'):
        rows.append(inventory_row(name, included, tiles, note))
        if included == '是':
            primary.extend(tiles)

    for split, name, note in [('train', '训练', '自动分割、交互微调、分类器共享的训练图块。'),
                              ('val', '验证', '东墙验证选权重。'), ('test', '测试', '同墙空间隔离测试。')]:
        add('140110-0045 东墙' + name, east[split], note)
    pilot = batch_tiles(WEST / 'pilot_01')
    controls = batch_tiles(WEST / 'pilot_01/reviewed_no_damage/initial_01_to_04', negative=True)
    add('140110-0045 西墙首批', pilot, '前四个位置由人工选择可见异常图块替换。')
    add('140110-0045 西墙无病害对照', controls, '首批四个原位置，经人工确认无病害后归档。')
    add('140110-0045 西墙固定抽样', batch_tiles(WEST / 'fixed_02'), '按空间分层抽样，保留阴性图块。')
    external = batch_tiles(EXT / '141122-0144')
    for wall, name in [('BH01', '东墙'), ('BH02', '西墙')]:
        selected = [t for t in external if wall in Path(t.source).name and wall in t.image.name]
        add('141122-0144 ' + name + '首批', selected, '另一处建筑的固定抽样外部测试。')
    total = inventory_row('主分析合计', '合计', primary,
                          '采用第一次标注；同一图块内按类别与 group_id 合并。实例为图块内计数。原始摄影曝光张数未知。')
    rows.append(total)
    add('140110-0045 东墙空间缓冲区', east['buffer'], '有标签，位于划分边界，未参与训练、验证或测试。', '排除')

    reader = batch_tiles(WEST / 'second_reader')
    key = read_json(ROOT / 'train_logs/west_pilot_01/second_reader_key.json')
    original = {t.image: t for t in pilot + controls}
    first = [original[ROOT / key[t.image.name]] for t in reader]
    if any((a.source, a.xy) != (b.source, b.xy) for a, b in zip(first, reader)):
        raise ValueError('Second-reader mapping differs from original coordinates')
    add('西墙六张复标图块·第一人', first, '西墙首批和无病害对照的子集；第一人标注作为主分析参考。', '重复图块')
    add('西墙六张复标图块·第二人', reader, '与第一人使用相同图块；仅用于标注者一致性。', '重复图块')

    fresh = batch_tiles(EXT / '141122-0144_fixed_03', pending=True)
    add('141122-0144 新增固定外测', fresh, '另行统计；空白表示没有可统计的人工标签。', '独立补充')
    by_name = {t.image.name: t for t in fresh}
    batch = EXT / 'operator_review_01'
    key = read_json(LOG / 'operator_reference_key.json')
    operator = []
    complete = 0
    for row in read_manifest(batch):
        image = batch / 'Images' / row['filename']
        reference = by_name[key[image.name]]
        if hashlib.sha256(image.read_bytes()).hexdigest() != row['sha256'] or image.read_bytes() != reference.image.read_bytes():
            raise ValueError(f'Operator image differs from registered reference: {image}')
        operator.append(reference)
        complete += completed_operator_review(row)
    add('141122-0144 真实交互操作子集', operator,
        f'取自新增固定外测；病害列统计独立参考标注。另有 {complete}/{len(operator)} 份正式操作记录已提交。', '重复图块')

    LOG.mkdir(parents=True, exist_ok=True)
    path = LOG / '数据用量.csv'
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(path)
    print(f"{total['图块数']} primary tiles, {total['已知病害实例数']} annotated tile instances")


if __name__ == '__main__':
    main()
