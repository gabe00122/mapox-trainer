"""All tracked training configs must validate against the current schema."""

from pathlib import Path

import pytest

from mapox_trainer.config import Config

CONFIG_DIR = Path(__file__).parent.parent / "config"


@pytest.mark.parametrize(
    "path", sorted(CONFIG_DIR.glob("*.json")), ids=lambda path: path.name
)
def test_tracked_configs_validate(path: Path):
    Config.model_validate_json(path.read_text(), strict=True)
