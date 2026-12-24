"""Plot every fixed building-B tile beside its two frozen seed-42 error maps."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from training.evaluate_external_repeat import PACKET, RESULTS, SavedMask, inputs, read, validate_run
from training.evaluate_west_pilot import load_tiles


OUT = Path('train_logs/mural_error_analysis')
PANEL = 302
MARGIN = 116
GAP = 12
ROW = PANEL + 19
TOP = 126
METHODS = ('unet', 'sam-proposals')
COLORS = ((251, 75, 54), (36, 157, 238), (91, 222, 112))


def font(size):
    for name in ('msyh.ttc', 'NotoSansCJK-Regular.ttc', 'simhei.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    raise RuntimeError('Install a Chinese display font to render these diagnostic images.')


def error_overlay(image, truth, prediction):
    base = np.asarray(image.convert('L').convert('RGB'))
    overlay = base.copy()
    for mask, color in zip((prediction & ~truth, truth & ~prediction, truth & prediction), COLORS):
        overlay[mask] = np.rint(.27 * base[mask] + .73 * np.asarray(color)).astype(np.uint8)
    return Image.fromarray(overlay)


def main():
    rows = inputs()
    tiles, refs = load_tiles(PACKET)
    with (RESULTS / 'per_tile.csv').open(encoding='utf-8-sig', newline='') as stream:
        scores = {(r['method'], Path(r['image']).name):r for r in csv.DictReader(stream)
                  if r['seed'] == '42' and r['method'] in METHODS}
    runs = {method: RESULTS / method / 'seed_42' for method in METHODS}
    for directory in runs.values():
        validate_run(directory, rows)
        if refs != read(directory/'scored.json')['reference_digests']:
            raise ValueError('References differ from the scored B16 set.')
    OUT.mkdir(parents=True, exist_ok=True)
    for code, wall in [('BH01','东墙'), ('BH02','西墙')]:
        wall_rows = [r for r in rows if code in Path(r['source']).stem]
        sheet = Image.new('RGB', (MARGIN + 3*(PANEL+GAP), TOP + ROW*len(wall_rows)), 'white')
        draw = ImageDraw.Draw(sheet)
        draw.text((12, 8), f'建筑 B · {wall} · 8 张固定图块', font=font(28), fill='#202120')
        xpos = MARGIN
        for color, label in zip(COLORS, ('多分出的病害像素', '遗漏的病害像素', '与参考重叠')):
            draw.rectangle((xpos,56,xpos+14,70),fill=color)
            draw.text((xpos+21,49),label,font=font(17),fill='#292a29')
            xpos += 232
        for i,label in enumerate(('原图','U-Net','同一 U-Net + SAM 2')):
            draw.text((MARGIN+i*(PANEL+GAP),86),label,font=font(20),fill='#202120')
        for i,r in enumerate(wall_rows):
            name = r['filename']
            path = PACKET / 'Images' / name
            entries = tiles[path]
            with Image.open(path) as source:
                image = source.convert('RGB')
            rgb = np.asarray(image)
            truth = np.zeros(rgb.shape[:2],bool)
            for _, instance in entries:
                h,w = instance.mask.shape
                truth[instance.y:instance.y+h, instance.x:instance.x+w] |= instance.mask.astype(bool)
            y = TOP + ROW*i
            draw.text((11,y+4),Path(name).stem.split(code+'_')[1],font=font(18),fill='#202120')
            draw.text((11,y+34),f'{len(entries)} 个病害',font=font(16),fill='#343634')
            panels = [image]
            for method,directory in runs.items():
                prediction = SavedMask(directory/name).predict(rgb)
                s = scores[method,name]
                metrics = (int(prediction.sum()), int((truth & prediction).sum()), int((truth | prediction).sum()))
                if metrics != tuple(int(s[k]) for k in ('pred_pixels','intersection','union')):
                    raise ValueError(f'Frozen counts differ: {name}/{method}')
                panels.append(error_overlay(image, truth, prediction))
            for j,panel in enumerate(panels):
                sheet.paste(panel.resize((PANEL,PANEL),Image.Resampling.LANCZOS),(MARGIN+j*(PANEL+GAP),y))
        path = OUT/f'stage_errors_{code}.jpg'
        sheet.save(path,quality=93,subsampling=0)
        print(path)


if __name__ == '__main__':
    main()
