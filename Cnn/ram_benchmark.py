"""Seeded RAM-only validation and test banks. No waveform serialization."""
from dataclasses import asdict, dataclass
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from Cnn.data import OFDMDataset
from Cnn.dynamic_ofdm import CLASSES, FrameConfig, generate_batch
from ofdm.config import OFDMConfig

GROUPS = {
    'TH1': ('G1_SHORT_NO_ISI', 'G1 · Khung ngắn không ISI', 2, 16, 8),
    'TH2': ('G2_LONG_NO_ISI', 'G2 · Khung dài không ISI', 8, 16, 8),
    'TH5': ('G3_SEVERE_ISI', 'G3 · Đa đường có ISI', 4, 4, 10),
}
SNR_GRID = list(range(-10, 21, 2))


def request_config(payload):
    """One validation path for HTTP and direct worker submissions."""
    from Cnn.dynamic_training import DynamicConfig
    preset = payload.get('preset', 'cpu_safe' if payload.get('device') == 'cpu' or not torch.cuda.is_available() else 'gpu_30pct')
    if preset not in {'cpu_safe', 'gpu_30pct', 'custom'}:
        raise ValueError('Preset phải là gpu_30pct, cpu_safe hoặc custom')
    values = {'samples_per_epoch':6144, 'batch_size':64} if preset == 'cpu_safe' else {}
    values.update(payload.get('dynamic_config', {}))
    for key in DynamicConfig.__dataclass_fields__:
        if key in payload: values[key] = payload[key]
    if 'payload_choices' in payload: values['payload_symbols_choices'] = payload['payload_choices']
    dynamic = DynamicConfig(**values)
    benchmark = RAMBenchmarkConfig(train_seed=payload.get('train_seed', payload.get('seed',2026)),
        val_seed=payload.get('val_seed',80001), test_seed=payload.get('test_seed',90001),
        val_samples=payload.get('val_samples',5760), test_samples=payload.get('test_samples',5760))
    return dynamic, benchmark


@dataclass
class RAMBenchmarkConfig:
    train_seed: int = 2026
    val_seed: int = 80001
    test_seed: int = 90001
    val_samples: int = 5760
    test_samples: int = 5760

    def __post_init__(self):
        seeds = [self.train_seed, self.val_seed, self.test_seed]
        if any(type(v) is not int or not 0 <= v < 2**32 for v in seeds):
            raise ValueError('Seed phải là số nguyên trong [0, 2^32 − 1]')
        if len(set(seeds)) != 3:
            raise ValueError('Train Seed, Validation Seed và Test Seed phải khác nhau để đảm bảo độc lập dữ liệu')
        for v in [self.val_samples, self.test_samples]:
            if type(v) is not int or not 288 <= v <= 23040 or v % 288:
                raise ValueError('Số mẫu Validation/Test phải là bội 288 trong [288, 23040] để cân bằng lớp, kênh và SNR')

    def manifest(self):
        return {**asdict(self), 'storage': 'ram', 'waveform_disk_bytes': 0,
                'generator_version': 3, 'namespace': {'train': 10, 'validation': 20, 'test': 30},
                'snr_reference': 'received', 'snr_grid': SNR_GRID,
                'groups': {k: {'group_id': v[0], 'name': v[1], 'num_payload_symbols': v[2],
                              'cp_length': v[3], 'num_taps': v[4]} for k, v in GROUPS.items()}}


def benchmark_sources(config):
    protocol = config.manifest()
    # Validation identity excludes train and test seeds, so comparisons use exactly the same exam.
    identity = {k: protocol[k] for k in ['val_seed', 'val_samples', 'generator_version', 'snr_reference', 'snr_grid', 'groups']}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    sources = {}
    for alias, (group_id, name, payload, cp, taps) in GROUPS.items():
        physical = OFDMConfig(num_payload_symbols=payload, payload_window_length=payload*64,
                              cp_length=cp, num_taps=taps, allow_isi=cp<taps-1).to_dict()
        sources[alias] = {'dataset_id': None, 'name': name, 'group_id': group_id,
                          'window_length': payload*64, 'config': physical, 'storage': 'ram',
                          'benchmark_fingerprint': digest, 'validation_seed': config.val_seed,
                          'test_seed': config.test_seed, 'val_samples': config.val_samples//3,
                          'test_samples': config.test_samples//3}
    return sources


def make_bank(config, role, *, device='cpu', cancel_check=None):
    """Generate once, keep paired normalized observations on CPU RAM for all branches."""
    if role not in ('validation', 'test'):
        raise ValueError('Invalid benchmark role')
    budget = config.val_samples if role == 'validation' else config.test_samples
    seed = config.val_seed if role == 'validation' else config.test_seed
    namespace = 20 if role == 'validation' else 30
    per_cell = budget // 288
    bank = {}
    for group_index, (alias, (_, _, payload, cp, taps)) in enumerate(GROUPS.items()):
        tensors = {b: [] for b in 'ABC'}
        labels, snrs, channels = [], [], []
        cell = 0
        for channel in ['awgn', 'rayleigh']:
            for snr in SNR_GRID:
                if cancel_check and cancel_check():
                    raise RuntimeError('Đã hủy sinh bộ kiểm định/kiểm thử RAM')
                # All three labels and both PDPs represented in each group/channel/SNR cell.
                cfg = FrameConfig(num_payload_symbols=payload, cp_length=cp, num_taps=taps,
                                  pdp='exponential' if cell % 2 else 'uniform',
                                  channel_mode=channel, snr_min_db=snr, snr_max_db=snr)
                sample = generate_batch(cfg, per_cell*3, seed=seed, epoch=group_index,
                                        batch_idx=cell, device=device, namespace=namespace)
                for b in 'ABC':
                    tensors[b].append(sample[b].cpu())
                labels.extend(sample['labels'].cpu().tolist())
                snrs.extend([snr]*per_cell*3)
                channels.extend([channel]*per_cell*3)
                del sample
                cell += 1
        labels = np.asarray(labels, dtype=np.int64)
        ids = np.arange(len(labels), dtype=np.int64) + namespace*1000000 + group_index*100000
        bank[alias] = {b: OFDMDataset(torch.cat(tensors[b]), labels, ids, snrs, channels, b, CLASSES) for b in 'ABC'}
    return bank


def evaluate_ram_run(run_dir, *, output_dir=None, device='auto', progress_callback=None, bank=None):
    from Cnn.evaluate import evaluate_dataset, load_model_checkpoint
    from Cnn.train import resolve_device
    directory = Path(output_dir or run_dir)
    manifest = json.loads((Path(run_dir)/'scenario_manifest.json').read_text(encoding='utf-8'))
    cfg = RAMBenchmarkConfig(**manifest['ram_benchmark_config'])
    if manifest['scenario_datasets'] != benchmark_sources(cfg):
        raise ValueError('Cấu hình benchmark RAM không khớp nguồn dữ liệu đã ghi')
    device = resolve_device(device)
    bank = bank or make_bank(cfg, 'test', device=device)
    rows = []
    checkpoints = sorted(Path(run_dir).glob('branch_*/seed_*/best.pt'))
    if manifest.get('persistent'):
        from Cnn.ram_state import checkpoint_for
        branches=list('ABC') if Path(run_dir).name=='ram_active' else manifest['branches']
        checkpoints=[checkpoint_for(run_dir,b) for b in branches if checkpoint_for(run_dir,b).exists()]
    if not checkpoints:
        raise FileNotFoundError('Lượt chạy chưa có checkpoint để chấm Test Seed')
    total = len(checkpoints)*3
    for checkpoint in checkpoints:
        model, meta = load_model_checkpoint(checkpoint, device)
        if (meta.get('scenario_datasets') != manifest['scenario_datasets'] or
                meta.get('dynamic_stream_manifest',{}).get('seed_roles') != cfg.manifest()):
            raise ValueError('Seed hoặc cấu hình benchmark RAM khác dữ liệu đã ghi trong checkpoint')
        for alias, sets in bank.items():
            if progress_callback and progress_callback(len(rows), total) is False:
                raise RuntimeError('Đã hủy kiểm thử RAM')
            result = evaluate_dataset(model, sets[meta['branch']], device, CLASSES, batch_size=48)
            groups = {}
            for prediction in result['predictions']:
                key = str(prediction['snr'])
                group = groups.setdefault(key, {'raw': np.zeros((3,3), int), 'by_channel': {}})
                channel_cm = group['by_channel'].setdefault(prediction['channel_type'], np.zeros((3,3), int))
                group['raw'][prediction['y_true'], prediction['y_pred']] += 1
                channel_cm[prediction['y_true'], prediction['y_pred']] += 1
            rows.append({'scenario': alias, 'group_id': GROUPS[alias][0], 'dataset_id': None,
                         'dataset_name': GROUPS[alias][1], 'branch': meta['branch'], 'seed': meta['training_seed'],
                         'accuracy': result['overall_accuracy'], 'macro_f1': result['macro_f1'],
                         'samples': result['total_samples'], 'class_names': CLASSES,
                         'per_class': result['per_class'], 'per_snr': result['per_snr'],
                         'per_snr_channel': result['per_snr_channel'],
                         'confusion_matrix': result['confusion_matrix_raw'],
                         'confusion_matrices_by_channel': {k:v['raw'] for k,v in result['confusion_matrices_by_channel'].items()},
                         'confusion_matrices_by_snr': groups})
        del model
    def serial(value):
        if isinstance(value, np.ndarray): return value.tolist()
        raise TypeError(type(value).__name__)
    report = {'scenario_datasets': manifest['scenario_datasets'], 'benchmark_protocol': cfg.manifest(), 'results': rows}
    clean = json.loads(json.dumps(report, default=serial, allow_nan=False))
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'scenario_evaluation.json').write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding='utf-8')
    with (directory/'scenario_evaluation.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['scenario','group_id','branch','seed','accuracy','macro_f1','samples'], extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)
    return clean


def train_ram(config, dynamic_config, benchmark_config, output_dir, *, progress_callback=None, cancel_check=None):
    from Cnn.ram_state import active_lock, validate_protocol
    root = Path(output_dir).parent/'ram_active'
    with active_lock(root):
        validate_protocol(root,benchmark_config)
        return _train_ram(config,dynamic_config,benchmark_config,output_dir,root,progress_callback=progress_callback,cancel_check=cancel_check)


def _train_ram(config, dynamic_config, benchmark_config, output_dir, root, *, progress_callback=None, cancel_check=None):
    from Cnn.dynamic_training import DynamicStream
    from Cnn.model import CNN1D
    from Cnn.train import resolve_device, set_seed, train_single_branch
    from Cnn.ram_state import atomic_save, cleanup_if_empty, validate_protocol
    from dataclasses import replace
    stream_seed = benchmark_config.train_seed
    anchor_seed = validate_protocol(root,benchmark_config)
    benchmark_config = replace(benchmark_config,train_seed=anchor_seed)
    directory = Path(output_dir)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError('Training output already exists')
    directory.mkdir(parents=True, exist_ok=True)
    sources = benchmark_sources(benchmark_config)
    manifest = {'training_mode': 'dynamic', 'architecture': 'se_rescnn1d', 'storage': 'ram',
                'persistent':True,'branches':config.branches,
                'scenario_datasets': sources, 'ram_benchmark_config': asdict(benchmark_config),
                'checkpoint_metric': 'worst_val_macro_f1'}
    (directory/'scenario_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    (directory/'seed_manifest.json').write_text(json.dumps(benchmark_config.manifest(), ensure_ascii=False, indent=2), encoding='utf-8')
    results = []
    try:
        atomic_save(manifest,root/'scenario_manifest.json',json_file=True)
        atomic_save(benchmark_config.manifest(),root/'seed_manifest.json',json_file=True)
        if not (root/'initial_weights.pt').exists():
            set_seed(anchor_seed)
            atomic_save(CNN1D().state_dict(),root/'initial_weights.pt')
        initial_weights = torch.load(root/'initial_weights.pt',map_location='cpu',weights_only=True)
        config.to_json(directory/'effective_config.json')
        device = resolve_device(config.device)
        bank = make_bank(benchmark_config, 'validation', device=device, cancel_check=cancel_check)
        for branch in config.branches:
            if cancel_check and cancel_check(): raise RuntimeError('Đã hủy huấn luyện RAM')
            seed = benchmark_config.train_seed
            set_seed(seed)
            if device.type == 'cuda': torch.cuda.reset_peak_memory_stats(device)
            splits = {}
            for alias in sources:
                val = bank[alias][branch]
                empty = OFDMDataset(torch.empty(0,2,val.L), np.empty(0,dtype=np.int64),
                                    np.empty(0,dtype=np.int64), [], [], branch, CLASSES)
                splits[alias] = (empty, val)
            stream = DynamicStream(dynamic_config, stream_seed, branch, device, cancel_check)
            stream.namespace = 10
            stream.manifest.update(generator_version=3, namespace=10, seed_roles=benchmark_config.manifest())
            (directory/'dynamic_stream_manifest.json').write_text(json.dumps(stream.manifest, ensure_ascii=False, indent=2), encoding='utf-8')
            atomic_save(stream.manifest,root/'dynamic_stream_manifest.json',json_file=True)
            result = train_single_branch(branch, seed, config, *splits['TH1'], CLASSES,
                initial_weights, directory, device, {**manifest, 'norm_epsilon':1e-12},
                progress_callback, scenario_splits=splits, dynamic_stream=stream,persistent_dir=root/f'branch_{branch}')
            results.append(result)
            if result['status'] == 'cancelled': break
    finally:
        if results:
            (directory/'training_summary.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
        summaries=[]
        for b in 'ABC':
            path=root/f'branch_{b}'/'run_metadata.json'
            if path.exists():
                entry=json.loads(path.read_text(encoding='utf-8'))
                entry.update(total_epochs=entry['total_epochs_trained'],checkpoint_path=str(root/f'branch_{b}'/'best.pt'))
                if (root/f'branch_{b}'/'best.pt').exists(): entry['status']='success'
                summaries.append(entry)
        if summaries:
            atomic_save(summaries,root/'training_summary.json',json_file=True)
        cleanup_if_empty(root)
    return {'status': results[-1]['status'], 'results': results}
