"""Export the Chinese Markdown manuscript as an editable Word document using Pandoc."""

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

from lxml import etree as ET


DEFAULT = Path(__file__).resolve().parents[1] / "train_logs/mural_auto_v1/论文初稿.md"
NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
}
W = "{%s}" % NS["w"]
PAGE_WIDTH = 11906
SIDE_MARGIN = 1247
TEXT_WIDTH = PAGE_WIDTH - 2 * SIDE_MARGIN


def word_element(parent, tag, **attributes):
    element = parent.find(W + tag)
    if element is None:
        element = ET.SubElement(parent, W + tag)
    for key, value in attributes.items():
        element.set(W + key, str(value))
    return element


def font_properties(run, east_asian, size):
    fonts = word_element(run, "rFonts")
    fonts.attrib.clear()
    for key in ("ascii", "hAnsi", "cs"):
        fonts.set(W + key, "Times New Roman")
    fonts.set(W + "eastAsia", east_asian)
    color = word_element(run, "color")
    color.attrib.clear()
    color.set(W + "val", "181818")
    word_element(run, "sz", val=size)
    word_element(run, "szCs", val=size)


def format_styles(root):
    run = root.find("w:docDefaults/w:rPrDefault/w:rPr", NS)
    font_properties(run, "宋体", 22)
    word_element(run, "lang", eastAsia="zh-CN")
    styles = {s.get(W + "styleId"): s for s in root.findall("w:style", NS)}
    for name, size in (("Title", 36), ("Heading1", 30), ("Heading2", 26), ("Heading3", 24)):
        paragraph = word_element(styles[name], "pPr")
        word_element(paragraph, "spacing", before=190, after=90)
        font_properties(word_element(styles[name], "rPr"), "黑体", size)
    body = word_element(styles["BodyText"], "pPr")
    word_element(body, "spacing", before=0, after=100, line=300, lineRule="auto")
    word_element(body, "jc", val="both")
    compact = word_element(styles["Compact"], "pPr")
    word_element(compact, "spacing", before=32, after=32, line=245, lineRule="auto")
    font_properties(word_element(styles["Compact"], "rPr"), "宋体", 20)
    for name in ("Caption", "TableCaption", "ImageCaption"):
        paragraph = word_element(styles[name], "pPr")
        word_element(paragraph, "jc", val="center")
        word_element(paragraph, "spacing", before=55, after=80, line=250, lineRule="auto")
        run = word_element(styles[name], "rPr")
        font_properties(run, "宋体", 20)
        word_element(run, "i", val=0)
    word_element(word_element(styles["Figure"], "pPr"), "jc", val="center")


def format_document(root):
    body = root.find("w:body", NS)
    section = body.find("w:sectPr", NS)
    word_element(section, "pgSz", w=PAGE_WIDTH, h=16838)
    word_element(section, "pgMar", top=1304, bottom=1304, left=SIDE_MARGIN, right=SIDE_MARGIN,
                 header=600, footer=600, gutter=0)
    first = True
    for paragraph in body.findall("w:p", NS):
        style = paragraph.find("w:pPr/w:pStyle", NS)
        if style is None:
            continue
        name = style.get(W + "val")
        content = "".join(paragraph.itertext(W + "t")).strip()
        if first and name == "Heading1":
            style.set(W + "val", "Title")
        elif re.fullmatch(r"Heading[2-9]", name):
            style.set(W + "val", f"Heading{int(name[-1]) - 1}")
        elif re.match(r"^表\s*[0-9]+(?:[\s　.．、]|$)", content):
            style.set(W + "val", "TableCaption")
        first = False
    # Both extents describe the same embedded image. Keep raster pixels intact.
    for inline in body.findall(".//wp:inline", NS):
        extent = inline.find("wp:extent", NS)
        width, height = (int(extent.get(k)) for k in ("cx", "cy"))
        ratio = min(TEXT_WIDTH * 635 / width, 7350000 / height)
        for size in (extent, inline.find(".//a:xfrm/a:ext", NS)):
            size.set("cx", str(round(ratio * width)))
            size.set("cy", str(round(ratio * height)))
    for table in body.findall("w:tbl", NS):
        props = word_element(table, "tblPr")
        word_element(props, "tblW", type="pct", w=5000)
        borders = word_element(props, "tblBorders")
        for edge in ("top", "bottom"):
            word_element(borders, edge, val="single", sz=8, color="555555")
        header = table.find("w:tr", NS)
        header_properties = header.find("w:trPr", NS)
        if header_properties is None:
            header_properties = ET.Element(W + "trPr")
            header.insert(0, header_properties)
        word_element(header_properties, "tblHeader", val=1)
        for paragraph in header.findall(".//w:p", NS):
            word_element(word_element(paragraph, "pPr"), "keepNext", val=1)


def export(source, destination):
    source = source.resolve()
    destination = destination.resolve()
    destination.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        plain, ready = (Path(temp) / name for name in ("pandoc.docx", "ready.docx"))
        subprocess.run(["pandoc", source.name, "--from=markdown", "--to=docx", "--metadata=lang:zh-CN",
                        "--fail-if-warnings", "--output", str(plain)], cwd=source.parent, check=True)
        with ZipFile(plain) as src, ZipFile(ready, "w") as dst:
            for info in src.infolist():
                data = src.read(info)
                if info.filename in ("word/document.xml", "word/styles.xml"):
                    root = ET.fromstring(data)
                    if info.filename == "word/document.xml":
                        format_document(root)
                    else:
                        format_styles(root)
                    data = ET.tostring(root, encoding="UTF-8", xml_declaration=True, standalone=True)
                dst.writestr(info, data)
        # Create the final file in its shared folder so it inherits that folder's
        # permissions rather than a private temp directory's Windows ACL.
        staging = destination.with_name(f".{destination.stem}.{uuid4().hex}.docx")
        try:
            with ready.open("rb") as src, staging.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            staging.replace(destination)
        finally:
            staging.unlink(missing_ok=True)
    print(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    export(args.source, args.output or args.source.with_suffix(".docx"))
