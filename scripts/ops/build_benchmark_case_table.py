#!/usr/bin/env python3
"""Build the Excel case table from Markdown, using only the Python standard library."""
from __future__ import annotations

import argparse
import csv
import json
from io import BytesIO
from pathlib import Path
import re
import unicodedata
from xml.etree import ElementTree as ET
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "docs/ops/BENCHMARK_CASE_TABLE.md"
OUTPUT = SOURCE.with_suffix(".xlsx")
NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
SHEETS = ("用例总表", "典配", "资源与并发", "入口", "数据集", "历史组件")
ET.register_namespace("", NS)
ET.register_namespace("r", REL)


def markdown_tables(text):
    tables, pending = [], []
    for line in [*text.splitlines(), ""]:
        if line.startswith("|"):
            pending.append(line)
            continue
        if not pending:
            continue
        parsed = [[cell.strip().replace("`", "") for cell in row[1:-1]]
                  for row in csv.reader(pending, delimiter="|", quoting=csv.QUOTE_NONE)]
        pending = []
        if len(parsed) < 2 or not all(re.fullmatch(r":?-+:?", cell) for cell in parsed[1]):
            raise ValueError("invalid Markdown table header")
        rows = [parsed[0], *parsed[2:]]
        if any(len(row) != len(rows[0]) for row in rows):
            raise ValueError("inconsistent Markdown table widths")
        tables.append(rows)
    if len(tables) != len(SHEETS) or len(tables[0]) != 8:
        raise ValueError("expected six table sections and exactly seven active cases")
    return tables


def column_name(index):
    result = ""
    while index:
        index, remainder = divmod(index - 1, 26)
        result = chr(65 + remainder) + result
    return result


def element(parent, tag, **attrs):
    return ET.SubElement(parent, f"{{{NS}}}{tag}", {key: str(value) for key, value in attrs.items()})


def xml_bytes(root):
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def sheet_xml(rows, widths):
    root = ET.Element(f"{{{NS}}}worksheet")
    last = f"{column_name(len(rows[0]))}{len(rows)}"
    element(root, "dimension", ref=f"A1:{last}")
    view = element(element(root, "sheetViews"), "sheetView", workbookViewId=0)
    element(view, "pane", ySplit=1, topLeftCell="A2", activePane="bottomLeft", state="frozen")
    element(root, "sheetFormatPr", defaultRowHeight=18)
    cols = element(root, "cols")
    for index, width in enumerate(widths, 1):
        element(cols, "col", min=index, max=index, width=width, customWidth=1)
    data = element(root, "sheetData")
    for number, values in enumerate(rows, 1):
        needed = max(sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in value)
                     / widths[i] for i, value in enumerate(values))
        height = 32 if number == 1 else max(48, min(300, (int(needed) + 2) * 16))
        row = element(data, "row", r=number, ht=height, customHeight=1)
        for index, value in enumerate(values, 1):
            cell = element(row, "c", r=f"{column_name(index)}{number}", t="inlineStr",
                           s=1 if number == 1 else (2 if number % 2 == 0 else 3))
            element(element(cell, "is"), "t").text = value
    element(root, "autoFilter", ref=f"A1:{last}")
    element(root, "pageMargins", left="0.25", right="0.25", top="0.5", bottom="0.5", header="0.2", footer="0.2")
    element(root, "pageSetup", paperSize=8, orientation="landscape", fitToWidth=1, fitToHeight=0)
    return xml_bytes(root)


def build_workbook(text):
    tables = markdown_tables(text)
    cases = json.loads((ROOT / "configs/pipelines/primary_review.json").read_text())["pipelines"]
    actual = [row[3].split("：", 1)[0] for row in tables[0][1:]]
    if len(set(actual)) != 7 or set(actual) != {row["case_id"] for row in cases}:
        raise ValueError("Markdown must contain the seven active inventory case IDs")
    workbook = ET.Element(f"{{{NS}}}workbook")
    sheets = element(workbook, "sheets")
    for index, name in enumerate(SHEETS, 1):
        node = element(sheets, "sheet", name=name, sheetId=index)
        node.set(f"{{{REL}}}id", f"rId{index}")
    relationships = ET.Element("Relationships", xmlns="http://schemas.openxmlformats.org/package/2006/relationships")
    content = ET.Element("Types", xmlns="http://schemas.openxmlformats.org/package/2006/content-types")
    for extension, kind in (("rels", "application/vnd.openxmlformats-package.relationships+xml"), ("xml", "application/xml")):
        ET.SubElement(content, "Default", Extension=extension, ContentType=kind)
    ET.SubElement(content, "Override", PartName="/xl/workbook.xml",
                  ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml")
    files = {"xl/workbook.xml": xml_bytes(workbook)}
    widths = ((22, 12, 14, 48, 72, 60, 26, 24, 26, 40), (22, 48, 48, 68), (24, 85, 75),
              (22, 45, 70, 24, 82, 78), (22, 65, 85, 80), (85, 75, 50))
    for index, rows in enumerate(tables, 1):
        ET.SubElement(relationships, "Relationship", Id=f"rId{index}", Type=f"{REL}/worksheet", Target=f"worksheets/sheet{index}.xml")
        ET.SubElement(content, "Override", PartName=f"/xl/worksheets/sheet{index}.xml",
                      ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml")
        files[f"xl/worksheets/sheet{index}.xml"] = sheet_xml(rows, widths[index - 1])
    ET.SubElement(relationships, "Relationship", Id="styles", Type=f"{REL}/styles", Target="styles.xml")
    ET.SubElement(content, "Override", PartName="/xl/styles.xml",
                  ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml")
    files["[Content_Types].xml"] = xml_bytes(content)
    files["xl/_rels/workbook.xml.rels"] = xml_bytes(relationships)
    files["_rels/.rels"] = (f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                            f'<Relationship Id="rId1" Type="{REL}/officeDocument" Target="xl/workbook.xml"/>'
                            '</Relationships>').encode()
    files["xl/styles.xml"] = f'''<styleSheet xmlns="{NS}">
<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font><font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font></fonts>
<fills count="4"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill><fill><patternFill patternType="solid"><fgColor rgb="FF1C5263"/><bgColor indexed="64"/></patternFill></fill><fill><patternFill patternType="solid"><fgColor rgb="FFF0F6F8"/><bgColor indexed="64"/></patternFill></fill></fills>
<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>
<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
<cellXfs count="4"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/><xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyAlignment="1"><alignment vertical="center" wrapText="1"/></xf><xf numFmtId="0" fontId="0" fillId="3" borderId="0" xfId="0" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf></cellXfs>
<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>
</styleSheet>'''.encode()
    output = BytesIO()
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        for name, body in files.items():
            info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, body)
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = build_workbook(SOURCE.read_text(encoding="utf-8"))
    if args.check:
        if not OUTPUT.is_file() or OUTPUT.read_bytes() != data:
            print("Excel differs from Markdown; rebuild the workbook")
            return 1
        print("Excel matches Markdown: seven active cases, six sheets")
    else:
        OUTPUT.write_bytes(data)
        print(OUTPUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
