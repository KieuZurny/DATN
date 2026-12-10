"""Canonical RAM weights and atomic checkpoint persistence."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
import torch


def atomic_save(value, path, *, json_file=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.'+path.name, suffix='.tmp')
    try:
        with os.fdopen(fd, 'wb') as handle:
            if json_file:
                handle.write(json.dumps(value, ensure_ascii=False, indent=2).encode('utf-8'))
            else:
                torch.save(value, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


@contextmanager
def active_lock(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root/'.lock').open('a+b') as handle:
        if os.fstat(handle.fileno()).st_size == 0:
            handle.write(b'0'); handle.flush()
        handle.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError('Trọng số RAM đang được huấn luyện hoặc xóa. Hãy chờ tác vụ hoàn tất.') from exc
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == 'nt': msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else: fcntl.flock(handle, fcntl.LOCK_UN)


def load_branch(root, branch):
    candidates = [Path(root)/f'branch_{branch}'/name for name in ('latest.pt','best.pt')]
    states = []
    for path in candidates:
        if path.exists():
            state = torch.load(path, map_location='cpu', weights_only=True)
            if state.get('branch') != branch:
                raise ValueError(f'Checkpoint không thuộc nhánh {branch}; không được nạp chéo nhánh')
            states.append(state)
    folder=Path(root)/f'branch_{branch}'
    if not states and (folder/'history.json').exists():
        raise ValueError(f'Nhánh {branch} có lịch sử nhưng thiếu trọng số. Không tự khởi tạo lại; hãy khôi phục hoặc chủ động xóa nhánh.')
    if not states: return None
    state=max(states,key=lambda s:s.get('total_epochs',0))
    history_path=folder/'history.json'
    if history_path.exists():
        history=json.loads(history_path.read_text(encoding='utf-8'))
        if history and len(history)>state.get('total_epochs',0):
            state={**state,'history':history,'total_epochs':len(history),
                'total_frames_seen':history[-1]['cumulative_train_frames']}
    next_ep=state.get('next_epoch',1)
    if state.get('history'):
        next_ep=max(next_ep,state['history'][-1]['epoch']+1)
    cursor=folder/'stream_cursor.json'
    if cursor.exists():
        next_ep=max(next_ep,json.loads(cursor.read_text(encoding='utf-8'))['next_epoch'])
    state['next_epoch']=next_ep
    return state


def validate_protocol(root, config):
    path = Path(root)/'scenario_manifest.json'
    if path.exists():
        manifest = json.loads(path.read_text(encoding='utf-8'))
        previous = manifest['ram_benchmark_config']
        for key in ('val_seed','test_seed','val_samples','test_samples'):
            if previous[key] != getattr(config,key):
                raise ValueError('Validation Seed, Test Seed và ngân sách benchmark phải giữ nguyên. Chỉ đổi sau khi chủ động xóa toàn bộ trọng số RAM.')
        from Cnn.ram_benchmark import benchmark_sources
        if manifest['scenario_datasets'] != benchmark_sources(config):
            raise ValueError('Phiên bản hoặc cấu hình Validation/Test khác mô hình đang lưu; không thể so kỷ lục')
        return previous['train_seed']
    return config.train_seed


def checkpoint_for(directory, branch, seed=None):
    directory=Path(directory)
    path=directory/'scenario_manifest.json'
    manifest=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    if manifest.get('persistent'):
        root=directory if directory.name=='ram_active' else directory.parent/'ram_active'
        anchor=manifest['ram_benchmark_config']['train_seed']
        if seed is not None and seed!=anchor: raise ValueError('Seed checkpoint RAM không khớp')
        return root/f'branch_{branch}'/'best.pt'
    return directory/f'branch_{branch}'/f'seed_{seed}'/'best.pt'


def epoch_payload(model, branch, seed, metadata, stream, history, optimizer, best_state,
                  best_rank, best_epoch, best_loss, best_acc, best_metrics, epoch, next_epoch):
    return {'state_dict':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
        'optimizer_state_dict':optimizer.state_dict(), 'optimizer_name':'AdamW',
        'model_config':{'architecture':model.architecture,'num_classes':3,'moment_version':model.moment_version},
        'class_mapping':['QPSK','16QAM','64QAM'],'branch':branch,'training_seed':seed,
        'L':128,'norm_info':{'type':'window_rms_unit_energy','epsilon':1e-12},
        'scenario_datasets':metadata['scenario_datasets'],'dynamic_stream_manifest':stream.manifest,
        'training_mode':'dynamic','architecture':model.architecture,'history':history,
        'best_state_dict':best_state,'best_rank':list(best_rank),'best_epoch':best_epoch,
        'best_val_loss':best_loss,'best_val_acc':best_acc,'best_validation_by_scenario':best_metrics,
        'total_epochs':epoch,'next_epoch':next_epoch,'total_frames_seen':stream.total,
        'total_generated_frames':stream.total,'cumulative_train_frames':stream.total}


def status(root):
    result = {}
    for branch in 'ABC':
        state = load_branch(root, branch)
        result[branch] = {'has_weights':state is not None,'total_epochs':state.get('total_epochs',0) if state else 0,
            'total_frames_seen':state.get('total_frames_seen',0) if state else 0,
            'best_epoch':state.get('best_epoch') if state else None,
            'best_macro_f1':state.get('best_rank',[None])[0] if state and state.get('best_epoch',0)>0 else None}
    protocol = Path(root)/'scenario_manifest.json'
    return {'branches':result,'protocol':json.loads(protocol.read_text(encoding='utf-8'))['ram_benchmark_config'] if protocol.exists() else None}


def cleanup_if_empty(root):
    root = Path(root)
    if not any((root/f'branch_{b}'/'latest.pt').exists() or (root/f'branch_{b}'/'best.pt').exists() for b in 'ABC'):
        for name in ('scenario_manifest.json','seed_manifest.json','dynamic_stream_manifest.json','training_summary.json','initial_weights.pt','scenario_evaluation.json','scenario_evaluation.csv','scenario_latency.json','scenario_latency.csv'):
            (root/name).unlink(missing_ok=True)


def reset_branch(root, branch):
    if branch not in 'ABC' or len(branch)!=1: raise ValueError('Nhánh không hợp lệ')
    root = Path(root).resolve()
    with active_lock(root):
        folder = (root/f'branch_{branch}').resolve()
        if folder.parent != root: raise ValueError('Đường dẫn nhánh không hợp lệ')
        for name in ('latest.pt','best.pt','history.json','run_metadata.json','stream_cursor.json'):
            (folder/name).unlink(missing_ok=True)
        summary=root/'training_summary.json'
        if summary.exists():
            atomic_save([r for r in json.loads(summary.read_text(encoding='utf-8')) if r.get('branch')!=branch],summary,json_file=True)
        report=root/'scenario_evaluation.json'
        if report.exists():
            data=json.loads(report.read_text(encoding='utf-8'))
            data['results']=[r for r in data.get('results',[]) if r.get('branch')!=branch]
            atomic_save(data,report,json_file=True)
        for name in ('scenario_latency.json','scenario_latency.csv'):
            (root/name).unlink(missing_ok=True)
        cleanup_if_empty(root)
    return status(root)
