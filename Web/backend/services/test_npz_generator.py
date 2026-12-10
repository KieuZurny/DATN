"""Export the existing RAM test generator in the unchanged OFDM NPZ contract."""
import json
from pathlib import Path

import numpy as np

from Cnn.dynamic_ofdm import CLASSES, FrameConfig, generate_batch
from ofdm.config import OFDMConfig
from ofdm.dataset import partition_frame_splits
from ofdm.modulation import calculate_ber, calculate_evm, demodulate_symbols
from ofdm.receiver import compute_channel_nmse, compute_true_channel_response


class TestNPZConfig(OFDMConfig):
    __test__ = False

    def validate(self):
        # The legacy config validates every shared field; PDP belongs to the RAM generator.
        OFDMConfig(**{**self.to_dict(), 'pdp': 'uniform'})
        if self.nfft != 64 or self.preamble_seed != 42 or self.fft_norm != 'ortho' or self.modulations != CLASSES:
            raise ValueError('Bộ sinh Test RAM yêu cầu NFFT=64, preamble seed=42, FFT ortho và QPSK/16QAM/64QAM')
        self.frame_config('awgn', 0)
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError('Seed phải nằm trong [0, 2^32)')

    def frame_config(self, channel, snr):
        return FrameConfig(num_payload_symbols=self.num_payload_symbols, cp_length=self.cp_length,
            num_taps=self.num_taps, pdp=self.pdp, channel_mode=channel, snr_min_db=snr, snr_max_db=snr,
            norm_epsilon=self.norm_epsilon, zf_epsilon=self.zf_epsilon)


def validate_test_npz_config(raw):
    try:
        cfg = TestNPZConfig(**raw)
        return True, cfg, {}, []
    except (TypeError, ValueError) as exc:
        return False, None, {}, [{'field':'config', 'reason':str(exc)}]


def generate_test_npz(config, num_frames_per_condition, snr_list, channel_types, output_dir,
                      dataset_name, progress_callback=None):
    config.validate()
    n = len(CLASSES) * len(channel_types) * len(snr_list) * num_frames_per_condition
    arrays = {b:np.empty((n, 2, config.payload_window_length), dtype=np.float32) for b in 'ABC'}
    arrays.update(labels=np.empty(n,dtype=np.int64), snrs=np.empty(n,dtype=np.float32),
                  frame_ids=np.arange(1,n+1,dtype=np.int64), splits=np.empty(n,dtype=np.int32))
    split_rng = np.random.default_rng(np.random.SeedSequence([config.seed, 4]))
    records = []
    offset = condition = 0
    for channel in channel_types:
        for snr in snr_list:
            for label, name in enumerate(CLASSES):
                splits = partition_frame_splits(num_frames_per_condition, config.split_ratios, split_rng)
                for start in range(0, num_frames_per_condition, 64):
                    count = min(64, num_frames_per_condition-start)
                    batch = generate_batch(config.frame_config(channel,snr), count, seed=config.seed,
                        epoch=condition, batch_idx=start, namespace=3, labels=[label]*count, device='cpu')
                    for b in 'ABC': arrays[b][offset:offset+count] = batch[b].numpy()
                    arrays['labels'][offset:offset+count] = label
                    arrays['snrs'][offset:offset+count] = snr
                    arrays['splits'][offset:offset+count] = splits[start:start+count]
                    for i in range(count):
                        raw = {b:batch['raw'][b][i].numpy() for b in 'ABC'}
                        payload = batch['payload'][i].flatten().numpy()
                        taps = batch['h'][i].numpy()
                        noise = batch['noise'][i].numpy()
                        clean = (batch['received'][i]-batch['noise'][i]).numpy()
                        records.append({'frame_id':offset+i+1, 'mod_type':name, 'mod_label':label,
                            'channel_type':channel, 'snr_nominal_db':float(snr),
                            'snr_measured_db':float(10*np.log10(np.mean(np.abs(clean)**2)/np.mean(np.abs(noise)**2))),
                            'noise_variance':float(np.mean(np.abs(clean)**2)*10**(-snr/10)),
                            'instantaneous_channel_power':float(np.sum(np.abs(taps)**2)),
                            'channel_nmse':float(compute_channel_nmse(batch['h_hat'][i].numpy(),compute_true_channel_response(taps,64))),
                            'evm_B':float(calculate_evm(payload,raw['B'])), 'evm_C':float(calculate_evm(payload,raw['C'])),
                            'ber_C':float(calculate_ber(demodulate_symbols(payload,name),demodulate_symbols(raw['C'],name))),
                            **{'rms_'+b:float(np.sqrt(np.mean(np.abs(raw[b])**2))) for b in 'ABC'},
                            'split':int(splits[start+i])})
                    offset += count
                    if progress_callback and progress_callback(offset,n) is False:
                        raise RuntimeError('Dataset generation cancelled by caller')
                condition += 1
    metadata = {'schema_version':config.schema_version, 'dataset_name':dataset_name, 'total_samples':n,
        'num_frames_per_condition':num_frames_per_condition, 'effective_snr_list':list(snr_list),
        'effective_channel_types':list(channel_types), 'window_length':config.payload_window_length,
        'modulations':list(CLASSES), 'split_mapping':{'0':'train','1':'val','2':'test'},
        'split_rounding_rule':'largest_remainder_hamilton_per_condition', 'config':config.to_dict(),
        'generator':'Cnn.dynamic_ofdm', 'snr_reference':'received', 'frame_records':records}
    root = Path(output_dir)
    np.savez_compressed(root/f'{dataset_name}.npz', **arrays)
    (root/f'{dataset_name}_meta.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    return arrays, metadata
