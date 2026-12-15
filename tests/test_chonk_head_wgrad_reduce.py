"""CPU checks for the exact Chonk head wgrad trace reducer."""

import importlib
from pathlib import Path

import pytest


@pytest.fixture
def reducer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/validation"))
    return importlib.import_module("chonk_head_wgrad_reduce")


def test_wgrad_roles_require_symbol_and_grid(reducer):
    add = "CUDAFunctor_add<float> LoadWithCast float, float, c10::BFloat16"
    assert reducer.kernel_role(add, (917504, 1, 1)) == "add.full"
    assert reducer.kernel_role(add, (387072, 1, 1)) == "add.tail"
    assert reducer.kernel_role(add, (917504, 2, 1)) == "unresolved"
    assert reducer.kernel_role("CUDAFunctor_add<float>", (917504, 1, 1)) == "unresolved"
    assert reducer.kernel_role("Cijk_Ailk_Bjlk_example", (3584, 64, 1)) == "gemm.full"
    assert reducer.kernel_role("Cijk_Ailk_Bjlk_example", (3584, 27, 1)) == "gemm.tail"
    assert reducer.kernel_role("FillFunctor<float>", (22407168, 1, 1)) == "zero"
    assert reducer.kernel_role("bfloat16_copy_kernel_cuda lambda(float)", (22407168, 1, 1)) == "cast"


def test_wgrad_call_exact_pairing_and_rank_local_gaps(reducer, monkeypatch):
    monkeypatch.setattr(reducer, "FULL", 1)
    monkeypatch.setattr(reducer, "CHUNKS", 1)
    roles = ["zero", "zero", "logits-replay", "dgrad", "gemm.full",
             "add.full", "gemm.tail", "add.tail", "cast", "cast"]
    kernels = [(10*i-3, 10*i, 10*i+5, 4, role) for i, role in enumerate(roles)]
    spans, gaps = reducer.reduce_call(kernels, (0, 100))
    assert reducer.union_ns(spans["gemm"]) == 10
    assert reducer.union_ns(spans["add"]) == 10
    assert reducer.union_ns(spans["wgrad"]) == 40
    assert gaps == {"gemm-to-add": [5, 5], "add-to-gemm": [5], "before-next-api-entry": [2, 2, 2],
                    "timestamp-overlap": [0, 0, 0]}
    with pytest.raises(ValueError, match="wrong backward sequence"):
        reducer.reduce_call(kernels[:5] + kernels[6:], (0, 100))
    kernels[5] = (47, 44, 55, 4, "add.full")
    _, gaps = reducer.reduce_call(kernels, (0, 100))
    assert gaps["timestamp-overlap"] == [1, 0, 0]
    assert gaps["gemm-to-add"] == [0, 5]
    kernels[5] = (47, 39, 55, 4, "add.full")
    with pytest.raises(ValueError, match="not ordered"):
        reducer.reduce_call(kernels, (0, 100))
