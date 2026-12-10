import hashlib
import json
from pathlib import Path
import pytest
import torch
from Cnn.config import TrainConfig
from Cnn.dynamic_training import DynamicConfig
from Cnn.ram_benchmark import RAMBenchmarkConfig, train_ram
from Cnn.ram_state import load_branch, reset_branch, atomic_save, active_lock
import Cnn.train as training


def digest(state):
    return hashlib.sha256(state['conv1.weight'].numpy().tobytes()).hexdigest()


def test_two_sessions_continue_isolated_branches_and_preserve_best(tmp_path,monkeypatch):
    original=training.train_one_epoch
    starts,frames,steps=[],[],[]
    def epoch(model,batches,criterion,optimizer,device):
        starts.append(digest(model.state_dict()))
        steps.append(max((float(s['step']) for s in optimizer.state.values()),default=0))
        batches=list(batches)
        frames.append(batches[0]['x'].clone())
        return original(model,batches,criterion,optimizer,device)
    monkeypatch.setattr(training,'train_one_epoch',epoch)
    calls=[]
    def validation(*args):
        score=.8 if len(calls)<18 else .1
        calls.append(score)
        return {'loss':1-score,'accuracy':score,'macro_f1':score}
    monkeypatch.setattr(training,'_validation_metrics',validation)
    cfg=TrainConfig(branches=list('ABC'),max_epochs=2,batch_size=3,device='cpu',training_seeds=[2026])
    dynamic=DynamicConfig(samples_per_epoch=6,batch_size=3,payload_symbols_choices=[1],cp_choices=[4])
    benchmark=RAMBenchmarkConfig(val_samples=288,test_samples=288)
    root=tmp_path/'ram_active'
    train_ram(cfg,dynamic,benchmark,tmp_path/'first')
    states={b:load_branch(root,b) for b in 'ABC'}
    best={b:(root/f'branch_{b}'/'best.pt').read_bytes() for b in 'ABC'}
    train_ram(cfg,dynamic,benchmark,tmp_path/'second')
    assert starts[0]==starts[2]==starts[4]
    for i,b in enumerate('ABC'):
        current=load_branch(root,b)
        assert starts[6+i*2]==digest(states[b]['state_dict'])
        assert steps[6+i*2]==4
        assert current['total_epochs']==4 and current['total_frames_seen']==24
        assert [r['epoch'] for r in current['history']]==[1,2,3,4]
        assert not torch.equal(frames[i*2],frames[6+i*2])
        assert (root/f'branch_{b}'/'best.pt').read_bytes()==best[b]
        assert current['best_rank']==[.8,.8] or current['best_rank'][0]==.8
    assert len({digest(load_branch(root,b)['state_dict']) for b in 'ABC'})==3
    assert not list((tmp_path/'second').rglob('*.pt'))
    with pytest.raises(ValueError,match='Seed'):
        train_ram(cfg,dynamic,RAMBenchmarkConfig(val_seed=80002,val_samples=288,test_samples=288),tmp_path/'bad')
    assert not (tmp_path/'bad').exists()
    cfg.branches=['A'];cfg.max_epochs=1
    changed=DynamicConfig(samples_per_epoch=9,batch_size=3,payload_symbols_choices=[2],cp_choices=[0],snr_min_db=0,snr_max_db=12)
    train_ram(cfg,changed,benchmark,tmp_path/'changed_domain')
    assert load_branch(root,'A')['total_epochs']==5
    assert load_branch(root,'A')['total_frames_seen']==33
    assert load_branch(root,'B')['total_epochs']==4
    latest_path=root/'branch_A'/'latest.pt'
    saved=latest_path.read_bytes()
    latest_path.unlink()
    fallback=load_branch(root,'A')
    assert fallback['total_epochs']==5 and fallback['total_frames_seen']==33
    assert fallback['next_epoch']==6
    latest_path.write_bytes(saved)
    keep=(root/'branch_B'/'latest.pt').read_bytes()
    reset_branch(root,'A')
    assert not (root/'branch_A'/'best.pt').exists()
    assert (root/'branch_B'/'latest.pt').read_bytes()==keep
    with active_lock(root):
        with pytest.raises(ValueError,match='đang'):
            reset_branch(root,'B')
    wrong={**load_branch(root,'B'),'branch':'A'}
    atomic_save(wrong,root/'branch_B'/'latest.pt')
    with pytest.raises(ValueError,match='nạp chéo'):
        load_branch(root,'B')


def test_atomic_write_failure_leaves_previous_checkpoint(tmp_path,monkeypatch):
    path=tmp_path/'best.pt'
    atomic_save({'value':1},path)
    import Cnn.ram_state as module
    def fail(*args): raise OSError('interrupted replace')
    monkeypatch.setattr(module.os,'replace',fail)
    with pytest.raises(OSError): atomic_save({'value':2},path)
    assert torch.load(path,weights_only=True)['value']==1
    assert not list(tmp_path.glob('*.tmp'))


def test_cancel_first_epoch_leaves_clean_state_and_branch_b_cancel_keeps_a_summary(tmp_path):
    cfg=TrainConfig(branches=['A'],max_epochs=2,batch_size=3,device='cpu',training_seeds=[2026])
    dynamic=DynamicConfig(samples_per_epoch=6,batch_size=3,payload_symbols_choices=[1],cp_choices=[4])
    benchmark=RAMBenchmarkConfig(val_samples=288,test_samples=288)
    root=tmp_path/'ram_active'
    calls=[0]
    def cancel_mid_epoch1():
        calls[0]+=1
        return calls[0]>=2
    with pytest.raises(RuntimeError):
        train_ram(cfg,dynamic,benchmark,tmp_path/'cancel_ep1',cancel_check=cancel_mid_epoch1)
    assert load_branch(root,'A') is None
    assert not (root/'scenario_manifest.json').exists()

    cfg_ab=TrainConfig(branches=['A','B'],max_epochs=1,batch_size=3,device='cpu',training_seeds=[2026])
    done_a=[False]
    def on_progress(info):
        if info['branch']=='A': done_a[0]=True
        return True
    with pytest.raises(RuntimeError):
        train_ram(cfg_ab,dynamic,benchmark,tmp_path/'cancel_b',progress_callback=on_progress,cancel_check=lambda:done_a[0])
    assert load_branch(root,'A')['total_epochs']==1
    assert load_branch(root,'B') is None
    summary=json.loads((root/'training_summary.json').read_text(encoding='utf-8'))
    assert [entry['branch'] for entry in summary]==['A']
