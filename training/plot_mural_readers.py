"""Make an offline, zoomable review sheet from the frozen paired reader annotations."""

import argparse
import base64
import json
from collections import defaultdict
from hashlib import sha256
from html import escape
from pathlib import Path

from PIL import Image


LABELS = dict(crack="裂隙", mud_stain="泥渍", paint_peeling="颜料层脱落",
              plaster_peeling="地仗层脱落", water_stain="水渍")


def checked(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"File differs from the scored annotation or image: {path}")
    return data


def read_shapes(image, hashes):
    if "json" not in hashes:
        if "review" not in hashes:
            raise ValueError(f"Missing annotation for {image}")
        return {}
    doc = json.loads(checked(image.with_suffix(".json"), hashes["json"]))
    groups = defaultdict(list)
    for i, shape in enumerate(doc["shapes"], 1):
        group = shape.get("group_id")
        groups[(shape["label"], ("shape", i) if group is None else ("group", group))].append((i, shape))
    return {tuple(i for i, _ in parts): (label, [shape["points"] for _, shape in parts])
            for (label, _), parts in groups.items()}


def shape_id(reader, ids):
    return reader + "+".join(map(str, ids))


def outline(reader, ids, polygons):
    paths = []
    for points in polygons:
        coords = " ".join(f"{x:.4f},{y:.4f}" for x, y in points)
        paths.append(f'<polygon points="{coords}"/>')
    return f'<g class="outline {reader}" data-id="{shape_id(reader, ids)}">{"".join(paths)}</g>'


def review_case(case, packet):
    image = packet / "Images" / case["blind_image"]
    photo = checked(image, case["second_hashes"]["png"])
    original = Path(case["first_image"])
    checked(original, case["first_hashes"]["png"])
    readers = {r: read_shapes(p, hashes) for r, p, hashes in [
        ("A", original, case["first_hashes"]), ("B", image, case["second_hashes"])]}
    info = case["comparisons"]["all_damage_class_agnostic"]
    matched = {"A": set(), "B": set()}
    rows = []
    for pair in info["pairs"]:
        a, b = tuple(pair["a_shape_indices"]), tuple(pair["b_shape_indices"])
        a_label, b_label = readers["A"][a][0], readers["B"][b][0]
        a_id, b_id = shape_id("A", a), shape_id("B", b)
        matched["A"].add(a)
        matched["B"].add(b)
        category = 0 if a_label != b_label else 2
        caption = f'{a_id} {LABELS[a_label]} ／ {b_id} {LABELS[b_label]}'
        description = ("类别不同" if category == 0 else "同类匹配") + f' · IoU {pair["iou"]:.2f}'
        rows.append((category, pair["iou"], f"{a_id} {b_id}", caption, description))
    layers = []
    for reader, groups in readers.items():
        if len(groups) != info[f"reader_{reader.lower()}_instances"]:
            raise ValueError(f"Instance grouping differs from agreement report: {image}")
        for ids, (label, polygons) in groups.items():
            layers.append(outline(reader, ids, polygons))
            if ids not in matched[reader]:
                entry = shape_id(reader, ids)
                rows.append((1, 0, entry, f"{entry} {LABELS[label]}", "未配对"))
    rows.sort(key=lambda row: (row[0], row[1]))
    buttons = "".join(f'<button class="region" data-order="{order}" data-shapes="{ids}"><b>{title}</b><small>{detail}</small></button>'
                      for order, _, ids, title, detail in rows)
    iou = info["iou"]
    status = "双方均判无病害" if iou is None else f'面积 IoU {iou:.1%} · 匹配 {len(info["pairs"])} 对'
    with Image.open(image) as im:
        w, h = im.size
    picture = base64.b64encode(photo).decode("ascii")
    return f"""<section hidden>
<h2>{escape(image.stem)} <span>对应原图 {escape(original.name)}</span></h2>
<p>A 标 {len(readers['A'])} 处 · B 标 {len(readers['B'])} 处 · {status}</p>
<div class="sheet"><svg viewBox="0 0 {w} {h}" data-w="{w}" data-h="{h}" aria-label="原图与两人标注">
<image width="{w}" height="{h}" href="data:image/png;base64,{picture}"/>{''.join(layers)}</svg>
<aside>{buttons or '<p>两人均未画出病害轮廓。</p>'}</aside></div></section>"""


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>西墙病害双人标注复核</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;max-width:1440px;background:#f7f6f2;color:#262c2b;font:16px/1.55 'Source Sans 3','Microsoft YaHei',sans-serif;padding:18px 3vw}
h1{font-size:25px;margin:0}h2{font-size:21px;margin:16px 0 0}h2 span,small{font-size:14px;font-weight:400;color:#465651}p{margin:6px 0 12px}
nav,.tools{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:10px 0}select,button{font:inherit;color:inherit;background:white;border:1px solid #93a39a;border-radius:4px;padding:4px 9px;cursor:pointer}
label{display:inline-flex;align-items:center;gap:3px}.key{width:22px;border-top:4px solid #008da9}.key.b{border-top:4px dashed #cf6209}
.sheet{display:grid;grid-template-columns:minmax(0,1fr) minmax(260px,360px);align-items:start;gap:16px}
svg{width:100%;height:auto;max-height:78vh;background:#151b19;display:block}
.outline polygon{fill:none;stroke:#25e5ff;stroke-width:2;vector-effect:non-scaling-stroke}.B polygon{stroke:#ffae36;stroke-dasharray:6 3}
.hide-a .A,.hide-b .B{display:none}.focus .outline:not(.selected){opacity:.23}.focus .selected polygon{stroke-width:3}
aside{max-height:78vh;overflow:auto}.region{width:100%;text-align:left;display:grid;padding:7px 10px;margin:0 0 5px}.region.active{outline:2px solid #315d4e;background:#e7f2eb}.region small{display:block}
@media(max-width:780px){.sheet{grid-template-columns:1fr}aside{max-height:42vh}}
</style>
<h1>西墙病害双人标注复核</h1>
<nav><label>图块 <select id="cases">OPTIONS</select></label>
<label><input type="checkbox" id="a" checked><i class="key"></i>A 初标</label>
<label><input type="checkbox" id="b" checked><i class="key b"></i>B 复标</label><button id="reset">查看整图</button></nav>
<nav id="shortcuts" aria-label="类别分歧">类别分歧</nav>
<p>点选右侧条目可放大对应位置。匹配按轮廓 IoU ≥ 0.50 做一对一配对，允许类别不同。“未配对”也可能来自边界差异或拆分、合并。编号对应各自 JSON 的形状顺序。</p>
SECTIONS
<script>
const cases = document.querySelector('#cases'), pages = Array.from(document.querySelectorAll('section'));
const a = document.querySelector('#a'), b = document.querySelector('#b');
function current(){return pages[cases.selectedIndex]}
function layers(){
  const s = current().querySelector('svg');
  s.classList.toggle('hide-a', !a.checked);
  s.classList.toggle('hide-b', !b.checked);
}
function reset(){
  const page = current(), s = page.querySelector('svg');
  s.setAttribute('viewBox', [0,0,s.dataset.w,s.dataset.h].join(' '));
  s.classList.remove('focus');
  page.querySelectorAll('.selected,.active').forEach(el=>el.classList.remove('selected','active'));
}
function change(){pages.forEach((page,i)=>page.hidden=i!==cases.selectedIndex);reset();layers()}
function zoom(button){
  reset();
  const s = current().querySelector('svg'), ids = button.dataset.shapes.split(' ');
  a.checked=true;b.checked=true;layers();
  const boxes = ids.map(id=>{
    const shape=s.querySelector('[data-id="'+id+'"]');
    shape.classList.add('selected');
    return shape.getBBox();
  });
  const x=Math.min(...boxes.map(b=>b.x)), y=Math.min(...boxes.map(b=>b.y));
  const right=Math.max(...boxes.map(b=>b.x+b.width)), bottom=Math.max(...boxes.map(b=>b.y+b.height));
  const w=Number(s.dataset.w), h=Number(s.dataset.h);
  const size=Math.min(Math.max(w,h),Math.max(100,right-x,bottom-y)*1.3);
  const left=Math.max(0,Math.min((x+right-size)/2,w-size)),top=Math.max(0,Math.min((y+bottom-size)/2,h-size));
  s.setAttribute('viewBox',[left,top,size,size].join(' '));
  s.classList.add('focus');button.classList.add('active');
}
document.querySelectorAll('.region').forEach(button=>button.onclick=()=>zoom(button));
pages.forEach((page,i)=>{
  page.querySelectorAll('.region[data-order="0"]').forEach(region=>{
    const jump=document.createElement('button');
    jump.textContent=cases.options[i].text.replace('.png','')+' · '+region.dataset.shapes;
    jump.onclick=()=>{cases.selectedIndex=i;change();zoom(region)};
    document.querySelector('#shortcuts').append(jump);
  });
});
document.querySelector('#shortcuts').hidden=!document.querySelector('.region[data-order="0"]');
cases.onchange=change;a.onchange=layers;b.onchange=layers;document.querySelector('#reset').onclick=reset;change();
</script></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, default=Path("mural_dataset_west/second_reader"))
    parser.add_argument("--agreement", type=Path, default=Path("train_logs/west_pilot_01/second_reader_agreement.json"))
    parser.add_argument("--out", type=Path, default=Path("train_logs/west_pilot_01/second_reader_review.html"))
    args = parser.parse_args()
    report = json.loads(args.agreement.read_bytes())
    checked(args.packet / "tiles.csv", report["manifest_sha256"])
    panels = [review_case(case, args.packet) for case in report["cases"]]
    options = "".join(f'<option>{escape(c["blind_image"])}</option>' for c in report["cases"])
    args.out.write_text(PAGE.replace("OPTIONS", options).replace("SECTIONS", "".join(panels)), encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
