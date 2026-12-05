import importlib

import pytest

MODULES = [
    "thai_asr",
    "thai_asr.augment",
    "thai_asr.config",
    "thai_asr.data",
    "thai_asr.inference",
    "thai_asr.metrics",
    "thai_asr.modeling",
    "thai_asr.synthetic",
    "thai_asr.text",
    "thai_asr.train",
]


@pytest.mark.parametrize("name", MODULES)
def test_import(name: str) -> None:
    importlib.import_module(name)
