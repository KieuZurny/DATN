"""Paired fresh-frame stress tests; never replace a run's fixed test artifacts."""
import time
import numpy as np
import torch
from Cnn.dynamic_ofdm import FrameConfig, generate_batch, CLASSES
from Cnn.evaluate import load_model_checkpoint
from Web.backend.services.cnn_service import find_best_checkpoint_for_branch


def evaluate_arbitrary(params, *, preview_snr=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models={}
    for selection in params['selections']:
        branch=selection['branch']
        if branch in models:raise ValueError('Mỗi nhánh chỉ chọn một checkpoint')
        path,_=find_best_checkpoint_for_branch(branch,selection['run_id'],selection['training_seed'])
        model,meta=load_model_checkpoint(path,device)
        if meta['class_mapping'] != CLASSES:raise ValueError('Class mapping mismatch')
        if meta.get('fixed_length') and meta.get('L') != params['num_payload_symbols']*64:raise ValueError('Checkpoint requires fixed length')
        models[branch]=model
    channels=[]; targets=[]; snrs=[]; predictions={b:[] for b in models}; times={b:0. for b in models}
    generation=0.
    previews = {}
    points=params['snr_values']; total=params['total_frames']; offset=0
    for i,snr in enumerate(points):
        n=total//len(points)+(i<total%len(points))
        for j in range(0,n,64):
            if device.type=='cuda':torch.cuda.synchronize()
            started=time.perf_counter()
            cfg=FrameConfig(num_payload_symbols=params['num_payload_symbols'],cp_length=params['cp_length'],
                num_taps=params['num_taps'],pdp=params['pdp'],channel_mode=params['channel_mode'],snr_min_db=snr,snr_max_db=snr)
            sample=generate_batch(cfg,min(64,n-j),seed=params['eval_seed'],epoch=i,batch_idx=j,device=device,label_offset=offset,namespace=3)
            offset+=len(sample['labels'])
            if device.type=='cuda':torch.cuda.synchronize()
            generation+=(time.perf_counter()-started)*1000
            targets.extend(sample['labels'].cpu().tolist());snrs.extend([snr]*len(sample['labels']))
            channels.extend(['rayleigh' if v else 'awgn' for v in sample['fading'].cpu().tolist()])
            for b,model in models.items():
                started=time.perf_counter()
                with torch.inference_mode():pred=model(sample[b]).argmax(-1)
                if device.type=='cuda':torch.cuda.synchronize()
                times[b]+=(time.perf_counter()-started)*1000
                predictions[b].extend(pred.cpu().tolist())
            if preview_snr is not None and abs(snr-preview_snr) < 1e-5:
                from Web.backend.services.cnn_live_service import visual_samples
                missing = [name for name in CLASSES if name not in previews]
                if missing:
                    previews.update(visual_samples(sample, models, offset-len(sample['labels']), snr, missing))
            del sample
    targets=np.asarray(targets);snrs=np.asarray(snrs); results=[]
    for b,values in predictions.items():
        from Web.backend.services.cnn_test_metrics import classification_metrics
        results.append({**classification_metrics(targets,values,snrs,channels,CLASSES),'branch':b,'inference_ms':times[b]})
    return {'config':params,'has_isi':params['channel_mode']!='awgn' and params['cp_length']<params['num_taps']-1,
            **({'visual_samples':previews} if preview_snr is not None else {}),
            'window_length':64*params['num_payload_symbols'],'total_frames':total,'generation_ms':generation,
            'snr_reference':'received','device':str(device),'results':results}
