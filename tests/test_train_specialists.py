import importlib.util
from pathlib import Path

import pytest


def _load_train_specialists():
    path = Path(__file__).parents[1] / "tools" / "train_specialists.py"
    spec = importlib.util.spec_from_file_location("train_specialists", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_selected_models_preserves_registry_order_and_dedupes():
    module = _load_train_specialists()

    assert module._selected_models(["gravion-code,gravion-chat", "gravion-code"]) == [
        "gravion-chat",
        "gravion-code",
    ]


def test_selected_models_rejects_unknown_models():
    module = _load_train_specialists()

    with pytest.raises(SystemExit, match="unknown Gravion specialist"):
        module._selected_models(["gravion-missing"])


def test_help_does_not_start_training(capsys):
    module = _load_train_specialists()

    with pytest.raises(SystemExit) as exc:
        module.main(["--help"])

    assert exc.value.code == 0
    assert "--models" in capsys.readouterr().out
