"""RAM-only protocol, physical invariants and signed statistical pooling."""
import numpy as np
import pytest
import torch

from Cnn.dynamic_ofdm import FrameConfig, simulate_ofdm_batch_gpu
from Cnn.ram_benchmark import RAMBenchmarkConfig, make_bank, benchmark_sources
from Cnn.model import CNN1D
from Cnn.se_model import QuadMomentPool1d
from ofdm.modulation import demodulate_symbols


@pytest.mark.parametrize('seeds',[(2026,2026,90001),(2026,80001,80001),(2026,80001,2026)])
def test_three_seed_keys_must_be_distinct(seeds):
    with pytest.raises(ValueError,match='Seed'):
        RAMBenchmarkConfig(*seeds)


def test_ram_bank_balanced_reproducible_independent_and_no_waveform_files(tmp_path):
    cfg=RAMBenchmarkConfig(val_samples=288,test_samples=288)
    val=make_bank(cfg,'validation')
    same=make_bank(cfg,'validation')
    test=make_bank(cfg,'test')
    for alias,length in [('TH1',128),('TH2',512),('TH5',256)]:
        assert val[alias]['A'].L==length
        for branch in 'ABC':
            v,t=val[alias][branch],test[alias][branch]
            assert torch.equal(v.tensors,same[alias][branch].tensors)
            assert not torch.equal(v.tensors,t.tensors)
            assert not set(v.frame_ids)&set(t.frame_ids)
            assert np.bincount(v.labels.numpy()).tolist()==[32,32,32]
            for channel in ['awgn','rayleigh']:
                for snr in range(-10,21,2):
                    mask=(v.snrs==snr)&(np.asarray(v.channel_types)==channel)
                    assert np.bincount(v.labels.numpy()[mask],minlength=3).tolist()==[1,1,1]
            np.testing.assert_allclose(v.tensors.square().sum(1).mean(-1),1,atol=2e-6)
    assert not list(tmp_path.iterdir())
    assert benchmark_sources(cfg)['TH2']['config']['num_payload_symbols']==8
    other=RAMBenchmarkConfig(train_seed=77,test_seed=88,val_samples=288,test_samples=288)
    assert benchmark_sources(cfg)['TH1']['benchmark_fingerprint']==benchmark_sources(other)['TH1']['benchmark_fingerprint']
    assert benchmark_sources(cfg)['TH1']['benchmark_fingerprint']!=benchmark_sources(RAMBenchmarkConfig(val_seed=123,val_samples=288,test_samples=288))['TH1']['benchmark_fingerprint']


def test_severe_isi_increases_bit_errors_at_high_snr_and_three_branches_are_rms_normalized():
    cfg=FrameConfig(num_payload_symbols=6,cp_length=16,num_taps=16,channel_mode='rayleigh',snr_min_db=60,snr_max_db=60)
    good=simulate_ofdm_batch_gpu(cfg,24,seed=57,labels=[2]*24)
    cfg.cp_length=0
    bad=simulate_ofdm_batch_gpu(cfg,24,seed=57,labels=[2]*24)
    def ber(batch):
        true=demodulate_symbols(batch['payload'].numpy().flatten(),'64QAM')
        rx=demodulate_symbols(batch['raw']['C'].numpy().flatten(),'64QAM')
        return np.mean(true!=rx)
    assert ber(good)==0
    assert ber(bad)>.02
    assert not good['has_isi'].any() and bad['has_isi'].all()
    for b in 'ABC':
        torch.testing.assert_close(bad[b].square().sum(1).mean(-1),torch.ones(24),atol=2e-6,rtol=0)


@pytest.mark.parametrize('length',[64,128,384,1024,2048])
def test_signed_se_resnet_forward_backward_variable_lengths(length):
    model=CNN1D()
    assert model.architecture=='se_rescnn1d' and 450000<=model.count_parameters()<=550000
    assert model.pool_norm.num_features==1024 and torch.count_nonzero(model.fc2.bias)==0
    x=torch.randn(1,2,length,requires_grad=True)
    model(x).square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_signed_skewness_changes_sign_without_nonfinite_gradient():
    x=torch.tensor([[[0.,0.,0.,3.]]],requires_grad=True)
    pool=QuadMomentPool1d()
    positive,negative=pool(x),pool(-x)
    assert positive[0,2]>0 and negative[0,2]<0
    torch.testing.assert_close(positive[:,2],-negative[:,2])
    positive.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_public_simulator_exposes_actual_gray_mapped_transmitted_bits():
    sample=simulate_ofdm_batch_gpu(FrameConfig(channel_mode='awgn',snr_min_db=60,snr_max_db=60),9,seed=16)
    for index,label in enumerate(sample['labels']):
        name=['QPSK','16QAM','64QAM'][int(label)]
        bits=sample['tx_bits'][index].cpu().numpy()
        np.testing.assert_array_equal(bits,demodulate_symbols(sample['payload'][index].numpy().flatten(),name))
        np.testing.assert_array_equal(bits,demodulate_symbols(sample['raw']['C'][index].numpy().flatten(),name))
