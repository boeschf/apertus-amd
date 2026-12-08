"""CPU evidence for the actual EP launcher ownership and terminal-record paths."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
@pytest.fixture
def p():
    spec=importlib.util.spec_from_file_location('upstream_ep_lifecycle',ROOT/'experiments/validation/uccl_library_ep_tests.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('preexisting',[False,True])
def test_actual_eight_rank_initial_barrier_agreement(p,tmp_path,monkeypatch,preexisting):
    output=tmp_path/'output/0';output.mkdir(parents=True)
    monkeypatch.setenv('SLURM_JOB_ID','999999')
    barrier=tmp_path/'uccl_barrier_old_ht_0';barrier.write_text('preserve')
    original=Path.glob
    monkeypatch.setattr(Path,'glob',lambda path,pattern:iter([barrier] if preexisting else []) if path==Path('/dev/shm') else original(path,pattern))
    def check(rank):
        try:return p.barrier_ownership(tmp_path,output,'intranode',rank)
        except ValueError as error:return str(error)
    with ThreadPoolExecutor(max_workers=8) as pool:result=list(pool.map(check,range(8)))
    assert len(list(output.glob('initial-ep-shm-*.json')))==8
    if preexisting:assert all('preexisting' in r for r in result)
    else:assert result==[[]]*8
    assert barrier.read_text()=='preserve'
