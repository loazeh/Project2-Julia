import json
from pathlib import Path

import pytest

from mobile_price.config import Config
from mobile_price.data import load_train
from price_agent import tool


def test_medians_match_the_training_data():
    medians = load_train(Config()).median()
    assert all(abs(medians[name] - value) <= 0.5 for name, value in tool.MEDIANS.items())


def test_ram_in_gb_is_converted_and_checked_against_the_question():
    assert tool.ground_arguments({"ram_mb": 3}, "a phone with 3 GB of RAM") == {"ram_mb": 3072}
    assert tool.ground_arguments({"ram_mb": 3000}, "a phone with 3GB of RAM") == {"ram_mb": 3072}
    assert tool.ground_arguments({"ram_mb": 3000}, "RAM 3,000 MB") == {"ram_mb": 3000}
    assert tool.ground_arguments({"ram_mb": 512}, "رام ٥١٢ ميجابايت") == {"ram_mb": 512}


def test_invented_or_broken_values_are_dropped():
    arguments = {"ram_mb": 2048, "battery_mah": 4000, "cores": "many", "camera_mp": None, "brand": 1}
    assert tool.ground_arguments(arguments, "RAM 2048 MB") == {"ram_mb": 2048}


def test_missing_ram_is_rejected_instead_of_guessed():
    with pytest.raises(tool.ToolInputError, match="RAM"):
        tool.predict_price_tier({"ram_mb": 4096}, "What tier is my phone?")


def test_tool_calls_the_part_1_model_and_marks_assumed_specs(price_api):
    result = tool.predict_price_tier({"ram_mb": 3900, "battery_mah": 1900}, "RAM 3900 MB, battery 1900 mAh")
    assert result["price_tier"] == "very high cost" and result["specs_assumed_average"] == 18
    imputed = price_api[0]["headers"]["X-Imputed-Features"].split(",")
    assert "wifi" in imputed and "ram" not in imputed


def test_specs_outside_the_training_data_are_flagged(price_api):
    result = tool.predict_price_tier({"ram_mb": 8192}, "8 GB of RAM")
    assert result["outside_training_range"] == ["ram_mb"]


def test_golden_answers_are_what_the_part_1_model_says(price_api):
    """If the Part 1 model is retrained and its answers change, the golden set must change with it."""
    lines = (Path(__file__).resolve().parents[2] / "evals" / "golden.jsonl").read_text(encoding="utf-8").splitlines()
    for row in (r for r in map(json.loads, lines) if r["type"] == "tool"):
        assert tool.can_answer(row["question"])
        tier = tool.predict_price_tier(row["arguments"], row["question"])["price_tier"]
        assert tier == f"{row['expected'][0][0]} cost", row["id"]
