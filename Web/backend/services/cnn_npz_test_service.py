"""Evaluate existing normalized NPZ frames without regenerating or rewriting them."""
import time
import numpy as np
import torch
from Cnn.data import load_cnn_bundle, OFDMDataset
from Cnn.evaluate import load_model_checkpoint, evaluate_dataset
from ofdm.modulation import get_constellation
from Web.backend.repositories.db import get_dataset_record
from Web.backend.services.cnn_service import find_best_checkpoint_for_branch
from Web.backend.services.cnn_test_metrics import classification_metrics


def evaluate_npz_test(request):
    started=time.perf_counter()
    record=get_dataset_record(request.dataset_id)
    if not record: raise ValueError('Không tìm thấy tệp NPZ đã chọn')
    arrays, meta, channels=load_cnn_bundle(record['npz_path'])
    indices=np.flatnonzero(arrays['splits']==2) if request.split=='test' else np.arange(len(arrays['labels']))
    if not len(indices): raise ValueError('Tệp không có khung thuộc split đã chọn')
    classes=meta['modulations']
    if classes!=['QPSK','16QAM','64QAM']: raise ValueError('class_mapping của NPZ không khớp ba lớp QPSK / 16QAM / 64QAM')
    cfg=meta.get('config',{})
    if not isinstance(cfg,dict) or any(k not in cfg for k in ('norm_epsilon','cp_length','num_taps','seed')):
        raise ValueError('Metadata NPZ thiếu cấu hình chuẩn hóa, CP, số tia hoặc Seed')
    if isinstance(cfg['norm_epsilon'],bool) or not isinstance(cfg['norm_epsilon'],(int,float)) or not np.isfinite(cfg['norm_epsilon']) or cfg['norm_epsilon']<=0:
        raise ValueError('norm_epsilon trong metadata NPZ không hợp lệ')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    metrics, samples={},{}
    preview_indices={name:int(indices[np.flatnonzero(arrays['labels'][indices]==i)[0]]) for i,name in enumerate(classes) if np.any(arrays['labels'][indices]==i)}
    for name,index in preview_indices.items():
        length=arrays['A'].shape[-1]
        positions=np.linspace(0,length-1,min(length,512),dtype=int)
        frame=meta['frame_records'][index]
        rms=frame.get('rms_C')
        constellation=get_constellation(name)/np.sqrt(float(rms)**2+meta['config']['norm_epsilon']) if rms is not None else np.array([],dtype=complex)
        rms_b=frame.get('rms_B')
        constellation_b=get_constellation(name)/np.sqrt(float(rms_b)**2+meta['config']['norm_epsilon']) if rms_b is not None else np.array([],dtype=complex)
        samples[name]={'frame_index':index,'frame_id':int(arrays['frame_ids'][index]),'modulation':name,
            'snr_db':float(arrays['snrs'][index]),'channel_type':channels[index],'window_length':length,
            'positions':positions.tolist(),'sampled':length>512,
            **{b:{'i':arrays[b][index,0,positions].tolist(),'q':arrays[b][index,1,positions].tolist()} for b in 'ABC'},
            'reference_constellation':{'i':constellation.real.tolist(),'q':constellation.imag.tolist()},
            'reference_constellation_B':{'i':constellation_b.real.tolist(),'q':constellation_b.imag.tolist()},
            'traditional_receiver':{'assumed_modulation':name,'ber':frame.get('ber_C'),'note':'BER tham chiếu lấy từ metadata của chính khung. NPZ không lưu bit phát để tính lại BER sau CNN.'},
            'branch_predictions':{}}
    for selection in request.selections:
        b=selection.branch
        if b in metrics: raise ValueError('Mỗi nhánh chỉ được chọn một checkpoint')
        path,_=find_best_checkpoint_for_branch(b,selection.run_id,selection.training_seed)
        model,checkpoint=load_model_checkpoint(path,device)
        if checkpoint.get('branch')!=b or checkpoint.get('class_mapping')!=classes:
            raise ValueError(f'Nhánh {b}: class_mapping hoặc nhánh checkpoint không khớp')
        epsilon=checkpoint.get('norm_info',{}).get('epsilon')
        if epsilon is None or not np.isclose(epsilon,meta['config']['norm_epsilon'],rtol=1e-12,atol=0):
            raise ValueError(f'Nhánh {b}: norm_epsilon không khớp tệp NPZ')
        if (checkpoint.get('fixed_length') or model.architecture=='legacy_cnn1d') and checkpoint.get('L')!=arrays[b].shape[-1]:
            raise ValueError(f'Nhánh {b}: checkpoint yêu cầu chiều dài cửa sổ cố định')
        dataset=OFDMDataset(arrays[b][indices],arrays['labels'][indices],arrays['frame_ids'][indices],arrays['snrs'][indices],
                           [channels[i] for i in indices],b,classes)
        timing=[]; tick=[0.]
        def begin(*args):
            if device.type=='cuda':torch.cuda.synchronize()
            tick[0]=time.perf_counter()
        def end(*args):
            if device.type=='cuda':torch.cuda.synchronize()
            timing.append((time.perf_counter()-tick[0])*1000)
        hooks=[model.register_forward_pre_hook(begin),model.register_forward_hook(end)]
        try:
            evaluated=evaluate_dataset(model,dataset,device,classes,batch_size=48)
        finally:
            for hook in hooks:hook.remove()
        predicted=[p['y_pred'] for p in evaluated['predictions']]
        metrics[b]={**classification_metrics(dataset.labels.numpy(),predicted,dataset.snrs,dataset.channel_types,classes),'branch':b,'inference_ms':sum(timing)}
        positions_by_index={int(index):p for p,index in enumerate(indices)}
        for name,index in preview_indices.items():
            row=evaluated['predictions'][positions_by_index[index]]
            samples[name]['branch_predictions'][b]={'predicted_modulation':row['pred_class'],
                'probabilities':{c:row['prob_'+c] for c in classes},'ber':None,'ber_note':'NPZ không lưu bit phát; không tính BER sau CNN từ nhãn dự đoán.'}
        del model
    return {'config_summary':{'source':'npz','dataset_id':request.dataset_id,'dataset_name':record['name'],'split':request.split,
        'window_length':arrays['A'].shape[-1],'cp_length':cfg['cp_length'],'num_taps':cfg['num_taps'],
        'has_isi':'rayleigh' in channels and cfg['cp_length']<cfg['num_taps']-1,'total_frames':len(indices),
        'eval_seed':cfg['seed'],'snr_list':sorted(set(float(arrays['snrs'][i]) for i in indices)),
        'waveform_disk_bytes':0,'snr_reference':meta.get('snr_reference','transmit')},
        'branch_metrics':metrics,'visual_samples':samples,'visual_sample':samples.get('16QAM') or next(iter(samples.values()),None),
        'generation_ms':0.,'elapsed_ms':(time.perf_counter()-started)*1000,'device':str(device)}
