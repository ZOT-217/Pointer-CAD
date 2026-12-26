import json
import runpy
from pathlib import Path

import pytest

from pcad_extended.training.sampling import action_blocks
from pcad_extended.training.train import validate_config


@pytest.mark.parametrize("gpus", [1, 2, 4])
def test_image_run_card_count(tmp_path, monkeypatch, gpus):
    script = Path(__file__).resolve().parents[1] / "scripts" / "prepare_image_run.py"
    prepare = runpy.run_path(str(script))["prepare"]
    original = Path.is_relative_to
    monkeypatch.setattr(
        Path,
        "is_relative_to",
        lambda path, root: original(path, tmp_path if root == "/mnt/afs" else root),
    )
    indexes = tmp_path / "training-ready"
    indexes.mkdir()
    (indexes / "train_records.jsonl").write_text('{"source":"test","record_key":"x"}\n')
    (tmp_path / "complete.json").write_text(
        '{"training":{"counts":{"val":{"ready":1}}}}'
    )
    (tmp_path / "config.json").write_text("{}")
    settings = tmp_path / "settings"
    prepare(tmp_path, tmp_path, settings, gpus=gpus)
    config = json.loads((settings / "config.json").read_text())
    monkeypatch.setenv("CAD_MLLM_AOSS_MIRROR", str(settings / "aoss"))
    monkeypatch.setenv(
        "CAD_MLLM_LOCAL_ASSET_MAP", str(settings / "local-asset-map.json")
    )
    validate_config(config)
    assert config["world_size"] == gpus
    assert config["grad_accumulation"] * gpus == 16
    assert config["global_actions_per_update"] == 16
    blocks = list(action_blocks(list(range(17)), 16, gpus))
    assert [len(rank) for rank in blocks[0][1]] == [16 // gpus] * gpus
    assert sum(map(len, blocks[1][1])) == 1
    with pytest.raises(ValueError, match="world_size"):
        validate_config(dict(config, world_size=3))
    with pytest.raises(ValueError, match="grad_accumulation"):
        validate_config(dict(config, grad_accumulation=1))
