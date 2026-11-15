import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from run import load_config


def test_experiments_read_from_config(tmp_path):
    config = {
        "quotes": "data/quotes.csv", "spot": 100, "rate": 0.03,
        "maturity": 0.25, "pay_strike": 100, "trigger": 110,
        "out": "results", "experiments": [
            {"n_states": 301, "grid_scale": 1.0, "trigger_offset": 0.0},
            {"n_states": 401, "grid_scale": 1.2, "trigger_offset": 5.0},
        ],
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    parsed = load_config(path)
    assert [i["n_states"] for i in parsed["experiments"]] == [301, 401]


def test_invalid_experiment_rejected(tmp_path):
    config = {
        "quotes": "data/quotes.csv", "spot": 100, "rate": 0.03,
        "maturity": 0.25, "pay_strike": 100, "trigger": 110,
        "out": "results", "experiments": [
            {"n_states": 1, "grid_scale": 1, "trigger_offset": 0},
        ],
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="n_states"):
        load_config(path)
