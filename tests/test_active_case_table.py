import json
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pytest

from runner.primary_review import ROOT, validate_inventory
from scripts.ops.build_benchmark_case_table import SOURCE, OUTPUT, NS, SHEETS, markdown_tables, build_workbook

EXPECTED = {"BM-TXT-02", "BM-IMG-01", "BM-AUD-01", "BM-VID-01", "BM-PDF-01", "BM-AD-05", "BM-VEC-01"}


def test_seven_active_cases_match_markdown_inventory_and_excel():
    value = json.loads((ROOT / "configs/pipelines/primary_review.json").read_text())
    assert validate_inventory(value) == []
    assert {r["case_id"] for r in value["pipelines"]} == EXPECTED
    text = SOURCE.read_text()
    tables = markdown_tables(text)
    assert {row[3].split(":")[0].split("：")[0] for row in tables[0][1:]} == EXPECTED
    assert {row[0] for row in tables[3][1:]} == EXPECTED
    assert {row[0] for row in tables[4][1:]} == EXPECTED
    assert OUTPUT.read_bytes() == build_workbook(text)
    ns = {"s": NS}
    with ZipFile(OUTPUT) as book:
        assert book.testzip() is None
        workbook = ET.fromstring(book.read("xl/workbook.xml"))
        assert [node.attrib["name"] for node in workbook.findall("s:sheets/s:sheet", ns)] == list(SHEETS)
        for i, expected in enumerate(tables, 1):
            sheet = ET.fromstring(book.read(f"xl/worksheets/sheet{i}.xml"))
            actual = [["".join(cell.itertext()) for cell in row] for row in sheet.findall("s:sheetData/s:row", ns)]
            assert actual == expected
            assert sheet.find("s:sheetViews/s:sheetView/s:pane", ns).attrib["state"] == "frozen"
            assert sheet.find("s:autoFilter", ns) is not None


def test_ads_subcomponents_cannot_reappear_as_active_business_entries():
    value = json.loads((ROOT / "configs/pipelines/primary_review.json").read_text())
    ads = next(r for r in value["pipelines"] if r["id"] == "ads")
    assert ads["internal_components"] == ["pipeline_ad_video_rosbag_ingest", "pipeline_ad_video_gop_dataloader"]
    ads["task"] = "tasks/pipeline_ad_video_rosbag_ingest.json"
    assert any("single parent" in error for error in validate_inventory(value))


def test_excel_generation_is_deterministic_and_rejects_wrong_case_counts():
    text = SOURCE.read_text()
    assert build_workbook(text) == build_workbook(text)
    first = next(line for line in text.splitlines() if line.startswith("| cross_arch | 文本"))
    with pytest.raises(ValueError, match="seven"):
        markdown_tables(text.replace(first + "\n", ""))
