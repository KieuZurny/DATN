"""Actual test-frame previews, paired classifiers and honest bit-error comparisons."""
import time
import numpy as np
import torch

from Cnn.dynamic_ofdm import CLASSES
from ofdm.modulation import demodulate_symbols, get_constellation


def visual_samples(sample, models, offset, snr, names):
    results = {}
    for name in names:
        indices = torch.where(sample['labels'] == CLASSES.index(name))[0]
        if len(indices) == 0: continue
        index = int(indices[0])
        payload = sample['payload'][index].flatten().cpu().numpy()
        bits = demodulate_symbols(payload, name)
        equalized = sample['raw']['C'][index].cpu().numpy()
        reference_bits = demodulate_symbols(equalized, name)
        reference_ber = float(np.mean(bits != reference_bits))
        predictions = {}
        for branch, model in models.items():
            with torch.inference_mode():
                probabilities = model(sample[branch][index:index+1]).softmax(-1)[0].cpu().tolist()
            predicted = CLASSES[int(np.argmax(probabilities))]
            recovered = demodulate_symbols(equalized, predicted)
            ber = float(np.mean(bits != recovered)) if len(recovered) == len(bits) else None
            predictions[branch] = {'predicted_modulation':predicted,
                'probabilities':dict(zip(CLASSES, probabilities)), 'ber':ber,
                'recovered_bit_count':len(recovered),
                'ber_note': 'Cùng chuỗi bit phát của khung này' if ber is not None else 'Không so được BER do sai điều chế và khác số bit/ký hiệu'}
        length = sample['A'].shape[-1]
        positions = np.linspace(0, length-1, min(512,length), dtype=int)
        def iq(branch):
            values = sample[branch][index].cpu().numpy()[:,positions]
            return {'i':values[0].tolist(), 'q':values[1].tolist()}
        reference = get_constellation(name) / np.sqrt(np.mean(np.abs(equalized)**2)+1e-12)
        reference_b = get_constellation(name) / np.sqrt(np.mean(np.abs(sample['raw']['B'][index].cpu().numpy())**2)+1e-12)
        results[name] = {'frame_index':offset+index, 'modulation':name, 'snr_db':snr,
            'channel_type':'rayleigh' if bool(sample['fading'][index]) else 'awgn',
            'window_length':length, 'positions':positions.tolist(), 'sampled':length>512,
            'A':iq('A'), 'B':iq('B'), 'C':iq('C'),
            'reference_constellation':{'i':reference.real.tolist(), 'q':reference.imag.tolist()},
            'reference_constellation_B':{'i':reference_b.real.tolist(), 'q':reference_b.imag.tolist()},
            'true_bit_count':len(bits), 'transmitted_bits_sha256':__import__('hashlib').sha256(bits.tobytes()).hexdigest(),
            'traditional_receiver':{'assumed_modulation':name, 'ber':reference_ber,
                'note':'Tham chiếu LS/ZF biết điều chế phát; không phải bộ nhận dạng mù.'},
            'branch_predictions':predictions}
    return results


def run_live_test(request):
    from Web.backend.services.cnn_arbitrary_service import evaluate_arbitrary
    from Web.backend.services.cnn_service import get_cnn_run_detail
    started = time.perf_counter()
    selections = [s.model_dump() for s in request.selections] if request.selections else []
    if not selections:
        detail = get_cnn_run_detail(request.run_id, request.training_seed)
        selections = [{'run_id':request.run_id,'branch':b,'training_seed':detail['training_seed']}
                      for b in 'ABC' if detail['branch_details'].get(b,{}).get('has_checkpoint')]
    if not selections: raise ValueError('Lượt chạy chưa có checkpoint')
    snrs = request.snr_list()
    preview_snr = request.preview_snr_db if request.preview_snr_db is not None else snrs[len(snrs)//2]
    if not any(abs(v-preview_snr)<1e-5 for v in snrs):
        raise ValueError('SNR khung mẫu phải nằm trong các mức SNR của bộ test vừa sinh')
    params = {'selections':selections, 'eval_seed':request.eval_seed,
        'num_payload_symbols':request.num_payload_symbols, 'cp_length':request.cp_length,
        'channel_mode':'mixed' if request.channel_type=='both' else request.channel_type,
        'num_taps':request.num_taps, 'pdp':request.pdp, 'snr_values':snrs, 'total_frames':request.total_frames}
    result = evaluate_arbitrary(params, preview_snr=preview_snr)
    samples = result.pop('visual_samples')
    metrics = {}
    for row in result['results']:
        matrix = np.asarray(row['confusion_matrix'])
        normalized = np.divide(matrix, matrix.sum(1,keepdims=True), out=np.zeros_like(matrix,dtype=float),where=matrix.sum(1,keepdims=True)!=0)
        metrics[row['branch']] = {**row,'confusion_matrix_raw':matrix.tolist(),'confusion_matrix_norm':normalized.tolist()}
    return {'config_summary':{'window_length':result['window_length'],'cp_length':request.cp_length,
        'num_taps':request.num_taps,'has_isi':result['has_isi'],'total_frames':request.total_frames,
        'eval_seed':request.eval_seed,'snr_list':snrs,'waveform_disk_bytes':0,'snr_reference':'received'},
        'branch_metrics':metrics,'visual_sample':samples.get(request.preview_mod_type),
        'visual_samples':samples,'generation_ms':result['generation_ms'], 'device':result['device'],
        'elapsed_ms':(time.perf_counter()-started)*1000}
