"""Vectorized paired OFDM observations on the selected torch device."""
from dataclasses import dataclass
import math
import numpy as np
import torch
from ofdm.modulation import get_constellation
from ofdm.transmitter import generate_preamble

CLASSES = ['QPSK', '16QAM', '64QAM']


@dataclass
class FrameConfig:
    num_payload_symbols: int = 2
    cp_length: int = 16
    num_taps: int = 8
    pdp: str = 'uniform'
    channel_mode: str = 'mixed'
    snr_min_db: float = -10.
    snr_max_db: float = 22.
    norm_epsilon: float = 1e-12
    zf_epsilon: float = 1e-6
    snr_reference: str = 'received'

    def __post_init__(self):
        for key, low, high in [('num_payload_symbols', 1, 32), ('cp_length', 0, 32), ('num_taps', 1, 16)]:
            value = getattr(self, key)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f'{key} must be in [{low}, {high}]')
        if self.pdp not in ('uniform', 'exponential') or self.channel_mode not in ('awgn', 'rayleigh', 'mixed'):
            raise ValueError('Invalid PDP/channel')
        if not all(math.isfinite(v) for v in (self.snr_min_db, self.snr_max_db)) or not -100 <= self.snr_min_db <= self.snr_max_db <= 100:
            raise ValueError('SNR must be finite and in [-100,100]')
        if self.snr_reference not in ('received', 'transmit'):
            raise ValueError('Invalid SNR reference')
        if any(not math.isfinite(v) or v <= 0 for v in (self.norm_epsilon, self.zf_epsilon)):
            raise ValueError('Normalization/regularization must be positive')


def stream_seed(seed, epoch=0, batch_idx=0, namespace=0):
    if type(seed) is not int or not 0 <= seed < 2**32 or min(epoch, batch_idx, namespace) < 0:
        raise ValueError('Invalid stream coordinates')
    return int(np.random.SeedSequence([seed, epoch, batch_idx, namespace]).generate_state(1,dtype=np.uint64)[0])


def extract_observations(received, config, preamble):
    n = received.shape[0]
    symbols = received[:, :(config.num_payload_symbols + 1) * (64 + config.cp_length)].reshape(n, -1, 64 + config.cp_length)
    useful = symbols[:, :, config.cp_length:]
    freq = torch.fft.fft(useful, norm='ortho', dim=-1)
    h = freq[:, 0] / preamble
    raw = {'A': useful[:, 1:].flatten(1), 'B': freq[:, 1:].flatten(1),
           'C': (freq[:, 1:] * h.conj()[:, None] / (h.abs().square()[:, None] + config.zf_epsilon)).flatten(1)}
    result = {key: torch.stack([z.real, z.imag], 1).float() /
              (z.abs().square().mean(-1) + config.norm_epsilon).sqrt()[:, None, None] for key, z in raw.items()}
    return {**result, 'raw': raw, 'h_hat': h}


def generate_batch(config: FrameConfig, batch_size: int, *, seed=2026, epoch=0, batch_idx=0,
                   device='cpu', label_offset=0, namespace=0, labels=None, include_bits=False):
    if type(batch_size) is not int or not 1 <= batch_size <= 5000:
        raise ValueError('batch_size must be in [1,5000]')
    config.__post_init__()
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(stream_seed(seed, epoch, batch_idx, namespace))
    if labels is None:
        labels = (torch.arange(batch_size, device=dev) + label_offset) % 3
        labels = labels[torch.randperm(batch_size, generator=gen, device=dev)]
    else:
        labels = torch.as_tensor(labels, dtype=torch.long, device=dev)
        if labels.shape != (batch_size,) or ((labels < 0) | (labels > 2)).any():
            raise ValueError('Invalid explicit modulation labels')
    lookup = torch.zeros(3, 64, dtype=torch.complex64, device=dev)
    for i, name in enumerate(CLASSES):
        values = torch.as_tensor(get_constellation(name), dtype=torch.complex64, device=dev)
        lookup[i, :len(values)] = values
    sizes = torch.tensor([4, 16, 64], device=dev)[labels]
    indices = (torch.rand(batch_size, config.num_payload_symbols, 64, generator=gen, device=dev) * sizes[:, None, None]).long()
    payload = lookup[labels[:, None, None], indices]
    preamble = torch.as_tensor(generate_preamble(64, 42), dtype=torch.complex64, device=dev)
    frequency = torch.cat([preamble.expand(batch_size, 1, 64), payload], 1)
    time = torch.fft.ifft(frequency, norm='ortho', dim=-1)
    transmitted = (torch.cat([time[..., -config.cp_length:], time], -1) if config.cp_length else time).flatten(1)
    powers = torch.ones(config.num_taps, device=dev)
    if config.pdp == 'exponential':
        powers = torch.exp(-torch.arange(config.num_taps, device=dev).float())
    powers = powers / powers.sum()
    h = torch.complex(torch.randn(batch_size, config.num_taps, generator=gen, device=dev),
                      torch.randn(batch_size, config.num_taps, generator=gen, device=dev)) * (powers / 2).sqrt()
    fading = torch.ones(batch_size, dtype=torch.bool, device=dev)
    if config.channel_mode == 'awgn':
        fading[:] = False
    elif config.channel_mode == 'mixed':
        fading = torch.arange(batch_size, device=dev) % 2 == 0
        fading = fading[torch.randperm(batch_size, generator=gen, device=dev)]
    h[~fading] = 0
    h[~fading, 0] = 1
    size = 1 << (transmitted.shape[-1] + config.num_taps - 2).bit_length()
    received = torch.fft.ifft(torch.fft.fft(transmitted, n=size) * torch.fft.fft(h, n=size))[:, :transmitted.shape[-1]]
    snrs = config.snr_min_db + (config.snr_max_db - config.snr_min_db) * torch.rand(batch_size, generator=gen, device=dev)
    reference = received.abs().square().mean(-1) if config.snr_reference == 'received' else torch.ones(batch_size, device=dev)
    variance = reference * 10.**(-snrs / 10)
    noise = torch.complex(torch.randn(received.shape, generator=gen, device=dev),
                          torch.randn(received.shape, generator=gen, device=dev)) * (variance / 2).sqrt()[:, None]
    result = extract_observations(received + noise, config, preamble)
    bits = {}
    if include_bits:
        bits['tx_bits'] = [((indices[i].flatten()[:,None] >> torch.arange(int(labels[i])*2+1,-1,-1,device=dev)) & 1).flatten().to(torch.uint8)
                           for i in range(batch_size)]
    return {**result, **bits, 'labels': labels, 'snrs': snrs, 'fading': fading, 'payload': payload,
            'transmitted': transmitted, 'received': received + noise, 'h': h,
            'noise': noise, 'has_isi': fading & (config.cp_length < config.num_taps - 1)}


def simulate_ofdm_batch_gpu(config, batch_size, **kwargs):
    """Public paired simulator; raw payload symbols retain the transmitted bit identity."""
    kwargs.setdefault('include_bits', True)
    return generate_batch(config, batch_size, **kwargs)
