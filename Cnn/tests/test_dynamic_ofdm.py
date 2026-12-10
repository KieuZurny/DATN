import numpy as np
import pytest
import torch
from Cnn.dynamic_ofdm import FrameConfig,generate_batch
from Cnn.model import CNN1D
from ofdm.receiver import process_rx_frame
from ofdm.transmitter import generate_preamble
from ofdm.modulation import demodulate_symbols


@pytest.mark.parametrize('symbols',[1,2,5,16])
@pytest.mark.parametrize('cp',[0,16])
def test_numpy_receiver_and_linear_channel_agree(symbols,cp):
    cfg=FrameConfig(num_payload_symbols=symbols,cp_length=cp,num_taps=8)
    b=generate_batch(cfg,6,seed=42)
    for i in range(6):
        tx=b['transmitted'][i].numpy();h=b['h'][i].numpy()
        received=np.convolve(tx,h)[:len(tx)]+b['noise'][i].numpy()
        assert np.allclose(received,b['received'][i].numpy(),atol=2e-6)
        a,f,c,_=process_rx_frame(received,generate_preamble(),cp_length=cp,num_payload_symbols=symbols)
        for key,z in zip('ABC',[a,f,c]):
            assert np.allclose(z,b['raw'][key][i].numpy(),atol=4e-4,rtol=2e-4)
    assert b['A'].shape==(6,2,symbols*64)
    assert torch.allclose(b['A'].square().sum(1).mean(-1),torch.ones(6),atol=2e-6)


def test_seeds_power_constellations_and_epoch_independence():
    cfg=FrameConfig(channel_mode='awgn',snr_min_db=60,snr_max_db=60)
    a=generate_batch(cfg,300,seed=3,epoch=1)
    again=generate_batch(cfg,300,seed=3,epoch=1)
    assert torch.equal(a['A'],again['A'])
    assert not torch.equal(a['A'],generate_batch(cfg,300,seed=3,epoch=2)['A'])
    for i,label in enumerate(a['labels'].tolist()):
        mod=['QPSK','16QAM','64QAM'][label]
        assert np.array_equal(demodulate_symbols(a['raw']['C'][i].numpy(),mod),demodulate_symbols(a['payload'][i].numpy().flatten(),mod))
    ray=generate_batch(FrameConfig(pdp='exponential'),3000)
    power=ray['h'][ray['fading']].abs().square().sum(-1).mean().item()
    assert .92<power<1.08


def test_dynamic_stream_balance_and_safe_batch_cancel():
    from Cnn.dynamic_training import DynamicStream,DynamicConfig
    stop=[False]
    stream=DynamicStream(DynamicConfig(samples_per_epoch=6,batch_size=3),2026,'B','cpu',lambda:stop[0])
    batches=stream.batches(1)
    batch=next(batches)
    assert torch.bincount(batch['y']).tolist()==[1,1,1]
    stop[0]=True
    with pytest.raises(RuntimeError,match='cancelled'):next(batches)
    assert stream.total==3


def test_high_snr_constellation_statistics_match_numpy_simulator():
    from ofdm.dataset import simulate_single_frame
    from ofdm.config import OFDMConfig
    batch=generate_batch(FrameConfig(channel_mode='awgn',snr_min_db=60,snr_max_db=60),180,seed=6)
    rngs=[np.random.default_rng(seed) for seed in (11,12,13)]
    for label,name in enumerate(['QPSK','16QAM','64QAM']):
        original=[]
        for i in range(40):
            sample=simulate_single_frame(name,'awgn',60.,i,OFDMConfig(),*rngs)
            z=sample['B'][0]+1j*sample['B'][1]
            original.append(np.mean(np.abs(z)**4))
        x=batch['B'][batch['labels']==label]
        fourth=x.square().sum(1).square().mean().item()
        assert abs(fourth-np.mean(original))<.08


@pytest.mark.parametrize('length',[64,128,256,512,1024,131])
def test_se_model_finite_backward_singleton_and_pool_size(length):
    model=CNN1D(architecture='se_rescnn1d')
    x=torch.randn(1,2,length)
    y=model(x)
    y.square().mean().backward()
    assert y.shape==(1,3) and torch.isfinite(y).all()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert model.get_layer_shapes(seq_len=length)[3][1]==(1,1024,1)
    assert 450000<=model.count_parameters()<=550000
