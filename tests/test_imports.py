"""Scaffold check: every module imports. Replace/extend with real tests per ticket."""
import importlib

import pytest

MODULES = ["paths", "data", "backbone", "unet", "diffusion", "gan", "metrics", "eval", "plots"]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    importlib.import_module(f"aml.{name}")


@pytest.mark.parametrize("name", ["unet", "diffusion", "gan"])
def test_model_exposes_predict(name):
    mod = importlib.import_module(f"aml.{name}")
    assert callable(getattr(mod, "predict", None))
    assert callable(getattr(mod, "train", None))
# done
