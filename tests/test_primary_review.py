import copy
import json
from pathlib import Path

from runner.primary_review import ROOT, validate_inventory


def inventory():
    return json.loads((ROOT / "configs/pipelines/primary_review.json").read_text())


def test_selected_inventory_is_valid_and_does_not_claim_team_freeze():
    value = inventory()
    assert validate_inventory(value) == []
    assert value["team_baselines"] is None
    assert all(not r["target_connected"] for r in value["pipelines"])


def test_inventory_rejects_duplicate_missing_and_unsafe_paths():
    value = inventory()
    value["pipelines"][-1] = copy.deepcopy(value["pipelines"][0])
    assert validate_inventory(value)
    value = inventory()
    value["pipelines"][0]["entry"] = "../outside.py"
    assert "text: invalid entry path" in validate_inventory(value)


def test_target_and_current_data_remain_separate():
    rows = {r["id"]: r for r in inventory()["pipelines"]}
    # Inputs come from the fixed contract; previous fixtures stay registered; targets are not marked connected.
    assert "fixtures/primary7/common_voice_22_0_audio.lance" in rows["audio"]["current_fixture"]
    assert any("librispeech" in p for p in rows["audio"]["previous_tasks"])
    assert all(r.get("input_contract") == "configs/pipelines/primary7_datasets.json"
               for k, r in rows.items() if k in ("text", "image", "audio", "video", "pdf"))
    assert "common_voice_22_0" in rows["audio"]["target_dataset"]
    assert "raw" in rows["pdf"]["unverified"][0].lower()
    assert "200000000" in rows["vector"]["target_dataset"]
