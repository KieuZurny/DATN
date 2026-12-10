"""On-the-fly training with fixed validation/test provenance."""
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import numpy as np
import torch
from Cnn.dynamic_ofdm import FrameConfig, generate_batch, stream_seed, CLASSES
from Cnn.model import CNN1D
from Cnn.train import train_single_branch, resolve_device, set_seed
from Cnn.data import compute_file_sha256, get_cnn_datasets, load_cnn_bundle
from ofdm.config import OFDMConfig
from ofdm.dataset import generate_dataset


@dataclass
class DynamicConfig:
    samples_per_epoch: int = 24576
    batch_size: int = 256
    snr_min_db: float = -10.
    snr_max_db: float = 22.
    payload_symbols_choices: list = field(default_factory=lambda: [2,4,6,8,12,16])
    cp_choices: list = field(default_factory=lambda: [4,8,12,16])
    min_taps: int = 2
    max_taps: int = 12

    def __post_init__(self):
        if type(self.samples_per_epoch) is not int or not 3 <= self.samples_per_epoch <= 98304 or self.samples_per_epoch % 3:
            raise ValueError('Số khung/epoch phải là bội 3 trong [3,98304]')
        if type(self.batch_size) is not int or not 1 <= self.batch_size <= 256:
            raise ValueError('Batch size trong [1,256]')
        for values, low, high in [(self.payload_symbols_choices,1,16),(self.cp_choices,0,32)]:
            if not isinstance(values,list) or not values or any(type(v) is not int or not low <= v <= high for v in values):
                raise ValueError('Miền sinh dữ liệu không hợp lệ')
        if type(self.min_taps) is not int or type(self.max_taps) is not int or not 1 <= self.min_taps <= self.max_taps <= 16:
            raise ValueError('Số tap trong [1,16]')
        FrameConfig(snr_min_db=self.snr_min_db,snr_max_db=self.snr_max_db)
        if not -15 <= self.snr_min_db <= self.snr_max_db <= 30:
            raise ValueError('Training SNR must be in [-15,30]')


class DynamicStream:
    def __init__(self, config, seed, branch, device, cancel_check=None, norm_epsilon=1e-12):
        self.config, self.seed, self.branch, self.device = config, seed, branch, device
        self.cancel_check = cancel_check
        self.norm_epsilon = norm_epsilon
        self.total = 0
        self.manifest = {**asdict(config), 'training_seed':seed, 'snr_reference':'received',
                         'stream_key':['training_seed','epoch','batch_idx'], 'generator_version':2,
                         'norm_epsilon':norm_epsilon, 'effective_cuda_microbatch':128}

    def batches(self, epoch):
        cfg = self.config
        for b, offset in enumerate(range(0,cfg.samples_per_epoch,cfg.batch_size)):
            if self.cancel_check and self.cancel_check():
                raise RuntimeError('Dynamic training cancelled')
            rng = np.random.default_rng(stream_seed(self.seed,epoch,b,1))
            frame = FrameConfig(num_payload_symbols=int(rng.choice(cfg.payload_symbols_choices)),
                cp_length=int(rng.choice(cfg.cp_choices)),num_taps=int(rng.integers(cfg.min_taps,cfg.max_taps+1)),
                pdp=str(rng.choice(['uniform','exponential'])),snr_min_db=cfg.snr_min_db,snr_max_db=cfg.snr_max_db,
                norm_epsilon=self.norm_epsilon)
            count = min(cfg.batch_size,cfg.samples_per_epoch-offset)
            sample = generate_batch(frame,count,seed=self.seed,epoch=epoch,batch_idx=b,device=self.device,label_offset=offset,
                                    namespace=getattr(self, 'namespace', 0))
            self.total += count
            batch = {'x':sample[self.branch], 'y':sample['labels']}
            del sample
            yield batch
            del batch


def fixed_benchmarks(root):
    paths = {}
    for name, symbols, cp in [('TH1',2,16),('TH2',4,16),('TH5',4,4)]:
        directory = Path(root) / 'fixed_benchmarks_v2' / name
        path = directory / f'{name}.npz'
        paths[name] = path
        if path.exists():
            try:
                load_cnn_bundle(path)
                continue
            except ValueError:
                pass
        cfg = OFDMConfig(num_payload_symbols=symbols,payload_window_length=64*symbols,cp_length=cp,allow_isi=cp<7,seed=90001)
        val, meta = generate_dataset(cfg,6,snr_list=list(range(-10,21,2)))
        other, test_meta = generate_dataset(OFDMConfig.from_dict({**cfg.to_dict(),'seed':90002},strict=False),6,snr_list=list(range(-10,21,2)))
        mask = val['splits'] == 2
        for key in ['A','B','C','labels','snrs']:
            val[key][mask] = other[key][mask]
        for i in np.flatnonzero(mask):
            meta['frame_records'][int(i)] = test_meta['frame_records'][int(i)]
            meta['frame_records'][int(i)]['split'] = 2
        meta['fixed_validation_seed'], meta['fixed_test_seed'] = 90001, 90002
        directory.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path,**val)
        path.with_name(f'{name}_meta.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    return paths


def train_dynamic(paths, config, dynamic_config, output_dir, *, dataset_ids=None, progress_callback=None, cancel_check=None):
    directory = Path(output_dir)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError('Training output already exists')
    directory.mkdir(parents=True,exist_ok=True)
    device = resolve_device(config.device)
    sources, bundles = {}, {}
    for name, path in paths.items():
        bundles[name] = load_cnn_bundle(path)
        arrays, meta, _ = bundles[name]
        if meta['modulations'] != CLASSES:
            raise ValueError('Dynamic benchmarks require QPSK/16QAM/64QAM mapping')
        sources[name] = {'dataset_id':(dataset_ids or {}).get(name),'name':meta.get('dataset_name',name),
            'data_path':str(Path(path).resolve()),'npz_sha256':compute_file_sha256(path),
            'json_sha256':compute_file_sha256(Path(path).with_name(Path(path).stem+'_meta.json')),
            'window_length':arrays['A'].shape[-1],'config':meta['config']}
    manifest = {'scenario_datasets':sources,'checkpoint_metric':'worst_val_macro_f1','training_mode':'dynamic','architecture':'se_rescnn1d'}
    eps = sources['TH1']['config']['norm_epsilon']
    if any(source['config']['norm_epsilon'] != eps for source in sources.values()):
        raise ValueError('Benchmark normalization conventions differ')
    (directory/'scenario_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    config.to_json(directory/'effective_config.json')
    results=[]
    for branch in config.branches:
        splits={name:get_cnn_datasets(source['data_path'],branch,bundle=bundles[name])[:2] for name,source in sources.items()}
        for seed in config.training_seeds:
            set_seed(seed)
            if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
            initial=CNN1D(architecture='se_rescnn1d').state_dict()
            stream=DynamicStream(dynamic_config,seed,branch,device,cancel_check,norm_epsilon=eps)
            (directory/'dynamic_stream_manifest.json').write_text(json.dumps(stream.manifest,indent=2),encoding='utf-8')
            result=train_single_branch(branch,seed,config,*splits['TH1'],CLASSES,initial,directory,device,
                {**sources['TH1'],**manifest,'norm_epsilon':eps},progress_callback,scenario_splits=splits,dynamic_stream=stream)
            results.append(result)
            if result['status']=='cancelled':break
        if results[-1]['status']=='cancelled':break
    (directory/'training_summary.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    return {'status':results[-1]['status'],'results':results}
