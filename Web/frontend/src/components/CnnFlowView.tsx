import { useEffect, useId, useRef, useState } from 'react';
import type { CSSProperties, KeyboardEvent } from 'react';
import { apiClient } from '../api/client';
import type { CNNRunDetail, CNNRunSummary, DatasetRecord } from '../types/api';
import type { ActivationLayer, ActivationTraceRequest, ActivationTraceResponse, BranchActivationTrace } from '../types/cnnFlow';
import { PlotView } from './PlotView';
import { SCENARIOS, type Scenario } from './DatasetGenerator';
import { bestSoFarTrace } from '../utils/cnnTraining';
import './cnnFlow.css';

const BRANCHES = ['A', 'B', 'C'] as const;
type Branch = typeof BRANCHES[number];
const COLORS = { A: '#2563eb', B: '#ea580c', C: '#7c3aed' };
const DESCRIPTION = { A: 'Sau bỏ CP · miền thời gian', B: 'Sau FFT · trước cân bằng', C: 'Sau LS/ZF · miền tần số' };
const format = (value: number | null) => value === null ? '—' : Number(value.toPrecision(4)).toLocaleString('vi-VN');


function Network({layers, step, onSelect, color, id, animate, classNames}: {layers: ActivationLayer[]; step: number; onSelect: (step: number) => void; color: string; id: string; animate: boolean; classNames: string[]}) {
  const columns = layers.map((layer, i) => ({x: 82 + i * 150, layer}));
  return <div className="cnn-flow-network-scroll">
    <svg className="cnn-flow-network" viewBox="0 0 1064 302" role="group" aria-label="Dòng tensor qua bảy giai đoạn CNN. Các đường nối minh họa luồng dữ liệu.">
      <defs><marker id={`${id}-arrow`} markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0 0 L7 3.5 L0 7" fill={color}/></marker></defs>
      {columns.slice(1).map((column, i) => <g key={`edge-${i}`} opacity={step >= i + 1 ? 0.65 : 0.22}>
        {/* Schematic tensor flow, not fully connected weights. */}
        <path className={animate && step === i + 1 ? 'cnn-flow-pulse' : ''} d={`M${columns[i].x + 62},154 H${column.x - 64}`} fill="none" stroke={color} strokeWidth="2" markerEnd={`url(#${id}-arrow)`}/>
      </g>)}
      {layers.map((layer, i) => {
        const {x} = columns[i];
        const peak = Math.max(...layer.channel_strengths, 1e-10);
        const totalUnits = layer.shape[1] ?? 0;
        const hasValues = layer.values.length > 0;
        const isInput = layer.key === 'input';
        const isSoftmax = layer.key === 'softmax';
        const isOutputClass = layer.key === 'logits' || isSoftmax;
        const schematicDots = totalUnits >= 128 ? 6 : totalUnits > 3 ? 4 : totalUnits || (isInput ? 2 : 3);
        const showEllipsis = !hasValues && totalUnits > 3;
        const nodeCount = hasValues ? layer.values.length : schematicDots;
        const slotCount = showEllipsis ? nodeCount + 1 : nodeCount;
        const spacing = isInput ? 38 : isOutputClass ? 28 : slotCount >= 8 ? 18 : slotCount >= 7 ? 19 : 22;
        const radius = isInput ? 12.5 : isOutputClass ? 9 : slotCount >= 7 ? 6.5 : 7.5;
        const nodeX = isInput ? x - 10 : isSoftmax ? x - 26 : x;
        const slotY = (slotIndex: number) => 154 + (slotIndex - (slotCount - 1) / 2) * spacing;
        const half = Math.floor(nodeCount / 2);
        const nodeY = (j: number) => slotY(showEllipsis && j >= half ? j + 1 : j);
        const subLabel = hasValues
          ? (totalUnits > layer.values.length ? `${layer.values.length}/${totalUnits} kênh` : 'Kích hoạt thật')
          : (totalUnits > 3 ? `Đại diện ${totalUnits} kênh` : `Đủ ${totalUnits} nút`);
        return <g key={layer.key} className="cnn-flow-layer" role="button" tabIndex={0}
          aria-label={`${i + 1}. ${layer.title}, ${layer.shape.join(' × ')}`} aria-pressed={i === step}
          onClick={() => onSelect(i)} onKeyDown={(event) => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); onSelect(i); } }}>
          <rect x={x-62} y="15" width="124" height="264" rx="14" fill={i === step ? color : '#f8fafc'} fillOpacity={i === step ? 0.08 : 1} stroke={i === step ? color : '#e2e8f0'} strokeWidth={i === step ? 2 : 1}/>
          <text x={x} y="40" textAnchor="middle" fill="#64748b" fontSize="11">BƯỚC {i+1}</text>
          <text x={x} y="62" textAnchor="middle" fill="#0f172a" fontSize="11.2" fontWeight="600">{layer.title}</text>
          {Array.from({length: nodeCount}, (_, j) => <circle key={j} cx={nodeX} cy={nodeY(j)} r={radius}
            fill={i <= step && hasValues ? color : '#e2e8f0'}
            fillOpacity={i <= step && hasValues ? 0.2 + 0.8 * (layer.channel_strengths[j] || 0) / peak : 1}
            stroke={i === step ? color : '#cbd5e1'}>
            <title>{layer.channel_indices[j] !== undefined ? `Kênh ${layer.channel_indices[j]} · trung bình |kích hoạt| = ${format(layer.channel_strengths[j])}` : `Sơ đồ kiến trúc (${totalUnits} kênh/nút)`}</title>
          </circle>)}
          {showEllipsis && <text x={x} y={slotY(half) + 4} textAnchor="middle" fontSize="14" fontWeight="700" fill="#64748b">⋮</text>}
          {isInput && <>
            <text x={nodeX + 22} y={nodeY(0) + 4} fontSize="12" fontWeight="600" fill="#334155">I</text>
            <text x={nodeX + 22} y={nodeY(1) + 4} fontSize="12" fontWeight="600" fill="#334155">Q</text>
          </>}
          {isSoftmax && Array.from({length: nodeCount}, (_, j) => (
            <text key={`cls-${j}`} x={nodeX + 15} y={nodeY(j) + 3.5} fontSize="10" fontWeight="600" fill="#334155">
              {classNames[j] || `Lớp ${j}`}
            </text>
          ))}
          <text x={x} y="247" textAnchor="middle" fontSize="11" fill="#334155">{layer.shape.join(' × ')}</text>
          <text x={x} y="266" textAnchor="middle" fontSize="10" fill="#64748b">{subLabel}</text>
        </g>;
      })}
    </svg>
  </div>;
}

function LayerDetail({layer, color}: {layer: ActivationLayer; color: string}) {
  const count = layer.position_indices.length;
  const peak = Math.max(Math.abs(layer.min ?? 0), Math.abs(layer.max ?? 0), 1e-10);
  return <section className="cnn-flow-detail" aria-label="Chi tiết lớp">
    <div className="cnn-flow-title"><h3>{layer.title}</h3><span className="cnn-flow-chip">{layer.shape.join(' × ')}</span></div>
    <p>{layer.description}</p>
    {layer.values.length ? <>
      <div className="cnn-flow-statline"><span>Min <b>{format(layer.min)}</b></span><span>Max <b>{format(layer.max)}</b></span><span>Trung bình <b>{format(layer.mean)}</b></span><span>Giá trị 0 <b>{((layer.zero_fraction ?? 0) * 100).toFixed(1)}%</b></span></div>
      <svg className="cnn-flow-heatmap" viewBox={`0 0 700 ${layer.values.length * 23 + 35}`} role="img" aria-label="Các kích hoạt thực, lấy mẫu theo kênh và vị trí">
        {layer.values.map((row, r) => <g key={r}>
          <text x="0" y={r*23+16} fill="#64748b" fontSize="11">{count === 1 ? 'Phần tử' : 'Kênh'} {layer.channel_indices[r]}</text>
          {row.map((value,c) => <rect key={c} x={82 + c*610/count} y={r*23} width={610/count-1} height="20" rx="2"
            fill={value < 0 ? '#0f766e' : color} fillOpacity={0.08 + Math.min(1, Math.abs(value)/peak)*0.92}>
            <title>{`Kênh ${layer.channel_indices[r]}, vị trí ${layer.position_indices[c]}: ${value.toPrecision(6)}`}</title>
          </rect>)}
        </g>)}
        <text x="82" y={layer.values.length*23+20} fontSize="11" fill="#64748b">{count > 1 ? `Vị trí ${layer.position_indices[0]} → ${layer.position_indices[count-1]}` : 'Vector sau phép biến đổi'}</text>
      </svg>
      <p className="cnn-flow-caption">{layer.sampled ? `Hiển thị ${layer.values.length} kênh × ${count} vị trí lấy mẫu đều. ` : ''}Thống kê dùng toàn bộ tensor; màu xanh ngọc là giá trị âm, màu nhánh là giá trị dương. Rê chuột vào ô để xem giá trị.</p>
    </> : <div className="cnn-flow-empty">Chế độ kiến trúc không có trọng số hoặc kích hoạt. Chọn checkpoint và tính suy luận để xem dữ liệu tại lớp này.</div>}
  </section>;
}

function History({trace, branch}: {trace: BranchActivationTrace; branch: string}) {
  const history = trace.history;
  if (!history.length) return <p className="cnn-flow-caption">{trace.history_notice || 'Checkpoint không có lịch sử học đi kèm.'}</p>;
  const scenarioRun = trace.checkpoint_metric === 'worst_val_macro_f1';
  return <details className="cnn-flow-history"><summary>Lịch sử huấn luyện · Nhánh {branch} · seed {trace.training_seed}</summary>
    <p className="cnn-flow-caption">Lịch sử train đã ghi, không thay đổi theo hoạt ảnh suy luận.{trace.history_sampled ? ' Hiển thị tối đa 500 epoch lấy mẫu đều.' : ''}</p>
    <div className="cnn-flow-history-grid">
      <PlotView title="Loss" height={240} data={['train_loss','val_loss'].map((key,i) => ({type:'scatter',mode:'lines+markers', x:history.map(h=>h.epoch),y:history.map(h=>h[key as 'train_loss'] ?? null),name:i?'Validation':'Train',line:{color:i?'#d97706':'#2563eb'}}))} layout={{xaxis:{title:'Epoch'},yaxis:{title:'Loss'}}}/>
      <PlotView title="Accuracy" height={240} data={['train_acc','val_acc'].map((key,i) => ({type:'scatter',mode:'lines+markers',x:history.map(h=>h.epoch),y:history.map(h=>h[key as 'train_acc'] === undefined ? null : h[key as 'train_acc']!*100),name:i?'Validation':'Train',line:{color:i?'#d97706':'#2563eb'}}))} layout={{xaxis:{title:'Epoch'},yaxis:{title:'Accuracy (%)',range:[0,100]}}}/>
      {scenarioRun && <PlotView title="Macro-F1 validation theo kịch bản" height={240} data={[
        ...SCENARIOS.map((name) => ({
          type:'scatter', mode:'lines+markers', name, x:history.map(h=>h.epoch),
          y:history.map(h=>typeof h[`${name}_val_macro_f1`] === 'number' ? 100 * h[`${name}_val_macro_f1`]! : null),
        })),
        {type:'scatter', mode:'lines', name:'Thấp nhất', x:history.map(h=>h.epoch),
          y:history.map(h=>typeof h.val_macro_f1_worst === 'number' ? 100 * h.val_macro_f1_worst : null), line:{dash:'dash'}},
        bestSoFarTrace(history),
      ]} layout={{xaxis:{title:'Epoch'},yaxis:{title:'Macro-F1 (%)',range:[0,100]},
        shapes: trace.best_epoch ? [{type:'line', x0:trace.best_epoch, x1:trace.best_epoch,
          y0:0, y1:100, line:{color:'#64748b',dash:'dot'}}] : []}} />}
    </div>
  </details>;
}

interface FlowExperiment {
  scenario: Scenario;
  branch: Branch;
  dataset?: DatasetRecord;
  detail?: CNNRunDetail;
  input?: {
    source: 'dataset' | 'simulate'; frameId: number; modulation: string; channel: string; snr: number; seed: number;
  };
  onScenarioChange: (scenario: Scenario) => void;
  onBranchChange: (branch: Branch) => void;
  onGoTo: (area: 'dataset' | 'train') => void;
}

export function CnnFlowView({datasets, runs, experiment}: {
  datasets: DatasetRecord[]; runs: CNNRunSummary[]; experiment?: FlowExperiment;
}) {
  const container = useRef<HTMLDivElement>(null);
  const requestId = useRef(0);
  const markerId = useId().replace(/:/g,'');
  const [mode,setMode] = useState<'architecture'|'inference'>(experiment?.detail ? 'inference' : 'architecture');
  const [source,setSource] = useState<'simulate'|'dataset'>(experiment?.input?.source ?? 'simulate');
  const [datasetId,setDatasetId] = useState(datasets[0]?.dataset_id || '');
  const [simDatasetId,setSimDatasetId] = useState('');
  const [frameId,setFrameId] = useState(experiment?.input?.frameId ?? 1);
  const [frameOverrides,setFrameOverrides]=useState<{num_payload_symbols?:number;cp_length?:number;num_taps?:number}>({});
  const [modulation,setModulation] = useState(experiment?.input?.modulation ?? '16QAM');
  const [channel,setChannel] = useState(experiment?.input?.channel ?? 'rayleigh');
  const [snr,setSnr] = useState(experiment?.input?.snr ?? 15);
  const [seed,setSeed] = useState(experiment?.input?.seed ?? 2026);
  const [runId,setRunId] = useState('');
  const [runDetail,setRunDetail] = useState<CNNRunDetail|null>(null);
  const [trainingSeed,setTrainingSeed] = useState<number|undefined>();
  const [loadingRun,setLoadingRun] = useState(false);
  const [runError,setRunError] = useState('');
  const [result,setResult] = useState<ActivationTraceResponse|null>(null);
  const [busy,setBusy] = useState(false);
  const [error,setError] = useState('');
  const [standaloneBranch,setStandaloneBranch] = useState<Branch>('A');
  const branch = experiment?.branch ?? standaloneBranch;
  const setBranch = experiment?.onBranchChange ?? setStandaloneBranch;
  const [step,setStep] = useState(0);
  const [playing,setPlaying] = useState(false);
  const [speed,setSpeed] = useState(900);
  const [fullscreen,setFullscreen] = useState(false);
  const [presentation,setPresentation] = useState(false);
  const [reduceMotion,setReduceMotion] = useState(false);

  useEffect(() => {
    const media = window.matchMedia('(prefers-reduced-motion: reduce)');
    const update = () => {setReduceMotion(media.matches);setPlaying(false);};
    update();media.addEventListener('change',update);
    return () => media.removeEventListener('change',update);
  },[]);
  useEffect(() => {
    if (!datasetId && datasets.length) setDatasetId(datasets[0].dataset_id);
  },[datasets,datasetId]);
  useEffect(() => {
    let cancelled=false;
    setRunDetail(null);setTrainingSeed(undefined);setRunError('');
    if (!runId) {setLoadingRun(false);return;}
    setLoadingRun(true);
    apiClient.getCnnRun(runId).then(detail=>{
      if (!cancelled) {setRunDetail(detail);setTrainingSeed(detail.training_seed ?? undefined);}
    }).catch(reason=>{if(!cancelled)setRunError(reason.message);}).finally(()=>{if(!cancelled)setLoadingRun(false);});
    return ()=>{cancelled=true;};
  },[runId]);
  const effectiveDatasetId = experiment ? experiment.dataset?.dataset_id : source === 'dataset' ? datasetId : simDatasetId;
  const effectiveRunId = experiment ? experiment.detail?.run_id : runId;
  const effectiveTrainingSeed = experiment ? experiment.detail?.training_seed ?? undefined : trainingSeed;
  const scenarioSource = experiment ? experiment.dataset : datasets.find(d=>d.dataset_id === simDatasetId);
  const possibleChannels = Object.keys(scenarioSource?.summary.channel_counts || {});
  const effectiveChannel = possibleChannels.length && !possibleChannels.includes(channel) ? possibleChannels[0] : channel;
  const inputKey = JSON.stringify([mode, source, frameId, frameOverrides, effectiveDatasetId, experiment?.scenario,
    source === 'simulate' ? [modulation, effectiveChannel, snr, seed] : null,
    mode === 'inference' ? [effectiveRunId, effectiveTrainingSeed, experiment?.branch] : null]);
  // Invalidate only controls used by the active request, including pending responses.
  useEffect(() => {
    requestId.current++;setResult(null);setBusy(false);setError('');setPlaying(false);setStep(0);
  },[inputKey]);
  useEffect(()=>()=>{requestId.current++;},[]);
  useEffect(()=>{setPlaying(false);setStep(0);},[branch]);
  const trace = result?.traces[branch];
  const layers = trace?.layers || result?.architecture || [];
  useEffect(()=>{
    if(!playing || reduceMotion || !layers.length) return;
    const timer=window.setInterval(()=>setStep(previous=>{
      if(previous >= layers.length-1){setPlaying(false);return previous;}
      return previous+1;
    }),speed);
    return ()=>window.clearInterval(timer);
  },[playing,speed,reduceMotion,layers.length]);
  useEffect(()=>{
    const handler=()=>setFullscreen(document.fullscreenElement===container.current);
    document.addEventListener('fullscreenchange',handler);
    return ()=>document.removeEventListener('fullscreenchange',handler);
  },[]);

  useEffect(() => {
    if (!presentation) return;
    const previousOverflow = document.body.style.overflow;
    const previousFocus = document.activeElement as HTMLElement | null;
    document.body.style.overflow = 'hidden';
    container.current?.querySelector('button')?.focus({preventScroll: true});
    const keydown = (event: globalThis.KeyboardEvent) => {
      if (event.key === 'Escape') { event.preventDefault(); setPresentation(false); }
      if (event.key === 'Tab') {
        const controls = Array.from(container.current?.querySelectorAll<HTMLElement>('button:not(:disabled), select:not(:disabled), input:not(:disabled), summary, [tabindex="0"]') || []);
        const first = controls[0], last = controls[controls.length - 1];
        if (event.shiftKey && document.activeElement === first) {event.preventDefault();last?.focus();}
        if (!event.shiftKey && document.activeElement === last) {event.preventDefault();first?.focus();}
      }
    };
    document.addEventListener('keydown', keydown);
    return () => {document.body.style.overflow = previousOverflow; document.removeEventListener('keydown', keydown); previousFocus?.focus({preventScroll: true});};
  }, [presentation]);

  const compute = async () => {
    const current=++requestId.current;
    setBusy(true);setError('');setResult(null);setPlaying(false);setStep(0);
    const request: ActivationTraceRequest = {mode,source_mode:source,dataset_id:effectiveDatasetId || undefined,
      ...(source==='simulate'?frameOverrides:{}),
      frame_id:frameId,mod_type:modulation,channel_type:effectiveChannel,snr_db:snr,seed,
      run_id:mode==='inference'?effectiveRunId:undefined, training_seed:effectiveTrainingSeed,
      branch:experiment ? branch : 'ALL'};
    try {
      const response=await apiClient.getActivationTrace(request);
      if(current!==requestId.current)return;
      setResult(response);
      if(!experiment&&mode==='inference'&&!response.traces[branch]) {
        const first=BRANCHES.find(name=>response.traces[name]);if(first)setBranch(first);
      }
    } catch(reason) {if(current===requestId.current)setError(reason instanceof Error?reason.message:'Không thể đọc dữ liệu.');}
    finally {if(current===requestId.current)setBusy(false);}
  };
  const selectStep = (index: number) => {setStep(index);setPlaying(false);};
  const toggleFullscreen = async () => {
    if(presentation) {setPresentation(false);return;}
    try {
      if(document.fullscreenElement===container.current) await document.exitFullscreen();
      else if(container.current?.requestFullscreen) await container.current.requestFullscreen();
      else setPresentation(true);
    } catch {setPresentation(true);}
  };
  const keyboard = (event: KeyboardEvent) => {
    if((event.target as HTMLElement).closest('button,input,select,summary')||!layers.length)return;
    if(event.key==='ArrowRight'){event.preventDefault();selectStep(Math.min(step+1,layers.length-1));}
    if(event.key==='ArrowLeft'){event.preventDefault();selectStep(Math.max(0,step-1));}
    if(event.code==='Space'&&!reduceMotion){event.preventDefault();if(step===layers.length-1)setStep(0);setPlaying(value=>!value);}
  };
  const input=result?.inputs[branch];
  const showPrediction=!!trace && step===layers.length-1;
  const color=COLORS[branch];
  return <div ref={container} className={`cnn-flow${presentation ? ' cnn-flow-presentation' : ''}`} role={presentation ? 'dialog' : undefined} aria-modal={presentation || undefined} aria-label={presentation ? 'Trình chiếu CNN' : undefined} style={{'--flow-color':color} as CSSProperties} onKeyDown={keyboard}>
    <div className="cnn-flow-heading"><div><span className="cnn-flow-eyebrow">TỪ TÍN HIỆU ĐẾN NHÃN ĐIỀU CHẾ</span><h2>Quan sát một lượt nhận dạng</h2><p>{experiment ? 'Đổi kịch bản để xem đầu vào thay đổi thế nào với cùng checkpoint của nhánh.' : 'Cùng một khung, ba nhánh và ba CNN độc lập. Chọn một lớp để xem dữ liệu bên trong.'}</p></div>
      <button type="button" className="btn" onClick={toggleFullscreen}>{fullscreen||presentation?'Thoát toàn màn hình':'Toàn màn hình'}</button></div>
    {presentation && <p className="cnn-flow-caption">Chế độ trình chiếu trong cửa sổ · nhấn Esc để thoát.</p>}
    <div className="cnn-flow-layout">
      <aside className="cnn-flow-panel cnn-flow-source"><h3>1. Đầu vào</h3>
        {experiment?.dataset && <>
          <label className="form-label" htmlFor={`${markerId}-scenario`}>Kịch bản</label>
          <select id={`${markerId}-scenario`} className="form-select" value={experiment.scenario}
            onChange={e=>experiment.onScenarioChange(e.target.value as Scenario)}>
            {SCENARIOS.map(name=><option key={name}>{name}</option>)}
          </select>
          {experiment.dataset
            ? <p className="cnn-flow-caption">{experiment.dataset.name} · FFT {experiment.dataset.config.nfft} · CP {experiment.dataset.config.cp_length} · L={experiment.dataset.window_length}</p>
            : <p className="cnn-flow-caption">Sinh trực tiếp trong RAM; đổi Payload, CP và số tia ở phần mở rộng.</p>}
        </>}
        <label className="form-label" htmlFor={`${markerId}-mode`}>Chế độ</label>
        <select id={`${markerId}-mode`} className="form-select" value={mode} onChange={e=>setMode(e.target.value as typeof mode)}><option value="architecture">Xem kiến trúc · không cần checkpoint</option><option value="inference">Suy luận từ checkpoint thật</option></select>
        <label className="form-label" htmlFor={`${markerId}-source`}>Nguồn khung</label>
        <select id={`${markerId}-source`} className="form-select" value={source} onChange={e=>setSource(e.target.value as typeof source)}><option value="simulate">Mô phỏng một khung mới</option>{(!experiment||experiment.dataset)&&<option value="dataset">Dataset đã đăng ký</option>}</select>
        {source==='dataset'?<>{!experiment && <><label className="form-label" htmlFor={`${markerId}-dataset`}>Dataset</label><select id={`${markerId}-dataset`} className="form-select" value={datasetId} onChange={e=>setDatasetId(e.target.value)}><option value="">Chọn bộ dữ liệu</option>{datasets.map(d=><option key={d.dataset_id} value={d.dataset_id}>{d.name}</option>)}</select></>}<label className="form-label" htmlFor={`${markerId}-frame`}>Frame ID</label><input id={`${markerId}-frame`} className="form-input" type="number" min="1" value={frameId} onChange={e=>setFrameId(Number(e.target.value))}/></>:<>
          {!experiment && datasets.length > 0 && <><label className="form-label" htmlFor={`${markerId}-sim-cfg`}>Cấu hình OFDM</label><select id={`${markerId}-sim-cfg`} className="form-select" value={simDatasetId} onChange={e=>setSimDatasetId(e.target.value)}><option value="">Baseline (FFT 64 · CP 16 · L=128)</option>{datasets.map(d=><option key={d.dataset_id} value={d.dataset_id}>{d.name}</option>)}</select></>}
          <div className="cnn-flow-form-row"><label>Điều chế<select className="form-select" value={modulation} onChange={e=>setModulation(e.target.value)}>{['QPSK','16QAM','64QAM'].map(m=><option key={m}>{m}</option>)}</select></label><label>Kênh<select className="form-select" value={effectiveChannel} onChange={e=>setChannel(e.target.value)}>{(possibleChannels.length ? possibleChannels : ['awgn','rayleigh']).map(name=><option key={name} value={name}>{name === 'awgn' ? 'AWGN' : 'Rayleigh'}</option>)}</select></label></div>
          <div className="cnn-flow-form-row"><label>SNR (dB)<input className="form-input" type="number" min="-100" max="100" value={snr} onChange={e=>setSnr(Number(e.target.value))}/></label><label>Seed mô phỏng<input className="form-input" type="number" min="0" value={seed} onChange={e=>setSeed(Number(e.target.value))}/></label></div>
        </>}
        {mode==='inference'&&experiment&&<div className="cnn-flow-caption">
          {effectiveRunId ? <>Checkpoint nhánh {branch} · seed {effectiveTrainingSeed}</> : <>Chưa chọn checkpoint nhánh {branch}.</>}
          <br /><button type="button" className="btn btn-sm" onClick={()=>experiment.onGoTo('train')}>Chọn lượt chạy ở Khu vực 1</button>
        </div>}
        {mode==='inference'&&!experiment&&<><label className="form-label" htmlFor={`${markerId}-run`}>Lượt train</label><select id={`${markerId}-run`} className="form-select" value={runId} onChange={e=>setRunId(e.target.value)}><option value="">Chọn lượt train</option>{runs.map(r=><option key={r.run_id} value={r.run_id}>{r.title}</option>)}</select>
          <label className="form-label" htmlFor={`${markerId}-seed`}>Seed checkpoint</label><select id={`${markerId}-seed`} className="form-select" value={trainingSeed??''} disabled={loadingRun} onChange={e=>setTrainingSeed(e.target.value?Number(e.target.value):undefined)}><option value="">{loadingRun?'Đang đọc checkpoint…':'Chọn seed'}</option>{runDetail?.available_seeds.map(s=><option key={s}>{s}</option>)}</select>{!runs.length&&<p className="cnn-flow-caption">Chưa có lượt train. Bạn vẫn có thể xem kiến trúc baseline.</p>}{runError&&<p role="alert">{runError}</p>}</>}
        {source==='simulate'&&<details><summary>Độ dài khung và kênh mở rộng</summary>
          {(['num_payload_symbols','cp_length','num_taps'] as const).map((key,i)=><label key={key}>{['Số ký hiệu payload','Độ dài CP','Số tap'][i]}<input className="form-input" type="number" min={key==='cp_length'?0:1} max={key==='num_taps'?16:32} value={frameOverrides[key]??scenarioSource?.config[key]??[2,16,8][i]} onChange={e=>setFrameOverrides({...frameOverrides,[key]:Number(e.target.value)})}/></label>)}
        </details>}
        <button className="btn btn-primary cnn-flow-compute" type="button" disabled={busy || (source==='dataset' && !effectiveDatasetId) || (mode==='inference'&&(!effectiveRunId||effectiveTrainingSeed===undefined||loadingRun))} onClick={compute}>{busy?'Đang tính…':mode==='architecture'?'Xem kiến trúc và đầu vào':'Tính kết quả'}</button>
        <div className="cnn-flow-branches" role="group" aria-label="Nhánh tín hiệu">{BRANCHES.map(b=><button type="button" key={b} aria-pressed={branch===b} style={{color:COLORS[b],borderColor:branch===b?COLORS[b]:undefined}} onClick={()=>setBranch(b)}>Nhánh {b}</button>)}</div>
        <p className="cnn-flow-caption">{DESCRIPTION[branch]}</p>
        {input&&<PlotView title={branch==='A'?'Dạng sóng I/Q sau chuẩn hóa':'Chòm sao I/Q sau chuẩn hóa'} height={245} data={branch==='A'?['i','q'].map((key,index)=>({type:'scatter',mode:'lines',x:input.positions,y:input[key as 'i'],name:key.toUpperCase(),line:{color:index?'#d97706':color}})):[{type:'scatter',mode:'markers',x:input.i,y:input.q,marker:{size:5,color},name:`Nhánh ${branch}`}]} layout={branch==='A'?{xaxis:{title:'Chỉ số mẫu'},yaxis:{title:'Biên độ'}}:{xaxis:{title:'I'},yaxis:{title:'Q',scaleanchor:'x',scaleratio:1}}}/>}
        {input?.sampled&&<p className="cnn-flow-caption">Biểu đồ lấy mẫu {input.positions.length} điểm; CNN vẫn nhận toàn bộ cửa sổ.</p>}
      </aside>
      <section className="cnn-flow-panel cnn-flow-center" aria-label="Dòng xử lý CNN" tabIndex={0}>
        <div className="cnn-flow-title"><h3>2. Dòng xử lý · Nhánh {branch}</h3><span className="cnn-flow-chip">{trace?'Forward thật':'Kiến trúc baseline'}</span></div>
        {error&&<div className="banner banner-error" role="alert">{error}</div>}
        {busy&&<p role="status">Đang đọc khung và tính các lớp CNN…</p>}
        {!result&&!busy&&<div className="cnn-flow-empty">Chọn nguồn và bấm nút bên trái. Chế độ kiến trúc không tạo xác suất hoặc kích hoạt giả.</div>}
        {result&&<>
          <div className="cnn-flow-frame"><strong>{experiment && `${experiment.scenario} · `}{result.frame_info.dataset_name || 'Khung mô phỏng'}</strong> · frame {result.frame_info.frame_id} · nhãn thật {result.frame_info.true_modulation} · {result.frame_info.channel_type.toUpperCase()} · {result.frame_info.snr_db} dB · L={input?.shape[2]}{result.frame_info.split?` · ${result.frame_info.split}`:''}</div>
          {result.errors[branch]&&<div className="banner banner-warn" role="status">Nhánh {branch}: {result.errors[branch]} · Chưa có kết quả. Sơ đồ dưới chỉ là baseline.</div>}
          <p className="cnn-flow-caption">Độ đậm của nút biểu diễn trung bình |kích hoạt| của kênh. Các đường nối chỉ là luồng tensor.</p>
          <Network layers={layers} step={step} onSelect={selectStep} color={color} id={markerId} animate={playing&&!reduceMotion} classNames={trace?.class_names || ['QPSK', '16QAM', '64QAM']}/>
          <div className="cnn-flow-controls" aria-label="Điều khiển phát lại">
            <button type="button" className="btn btn-primary" disabled={reduceMotion} onClick={()=>{if(step===layers.length-1)setStep(0);setPlaying(value=>!value);}}>{playing?'Tạm dừng':'Phát'}</button>
            <button type="button" className="btn" disabled={step===0} onClick={()=>selectStep(step-1)}>← Trước</button>
            <button type="button" className="btn" disabled={step===layers.length-1} onClick={()=>selectStep(step+1)}>Tiếp →</button>
            <button type="button" className="btn" onClick={()=>{setStep(0);setPlaying(!reduceMotion);}}>Phát lại</button>
            <label>Tốc độ <select value={speed} onChange={e=>setSpeed(Number(e.target.value))}><option value={1600}>Chậm</option><option value={900}>Vừa</option><option value={450}>Nhanh</option></select></label>
            <span>Bước {step+1}/{layers.length}</span>
          </div>
          <label className="cnn-flow-step-label">Lớp đang xem<input aria-label="Bước suy luận" type="range" min="0" max={layers.length-1} value={step} onChange={e=>selectStep(Number(e.target.value))}/></label>
          <p className="cnn-flow-caption">{trace?'Phát lại một lượt suy luận đã tính; không phải train hay đồng hồ xử lý.':'Đang xem kiến trúc, chưa có kích hoạt hay dự đoán.'} {reduceMotion?'Đã bật giảm chuyển động; dùng nút bước hoặc chọn lớp.':'Có thể dùng phím ← / → và Space khi sơ đồ có tiêu điểm.'}</p>
          {layers[step]&&<LayerDetail layer={layers[step]} color={color}/>}
          {trace&&<History trace={trace} branch={branch}/>}
        </>}
      </section>
      <aside className="cnn-flow-panel cnn-flow-output" aria-label="Kết quả nhận dạng"><h3>3. Kết quả</h3>
        {showPrediction?<><div className="cnn-flow-prediction"><span>Nhãn dự đoán</span><strong>{trace.predicted_class}</strong><span>{trace.is_correct?'Đúng nhãn của khung':'Khác nhãn của khung'}</span></div>
          {trace.class_names.map((name,index)=><div className="cnn-flow-probability" key={name}><div><span>{name}</span><b>{(trace.probabilities[index]*100).toFixed(2)}%</b></div><div className="cnn-flow-track"><span style={{width:`${trace.probabilities[index]*100}%`,background:color}}/></div><small>Logit {format(trace.logits[index])}</small></div>)}
          <p className="cnn-flow-caption">Xác suất của khung này không phải accuracy của mô hình.</p>
        </>:<div className="cnn-flow-empty">{trace?'Đi tới bước Softmax để xem dự đoán của lượt forward này.':'Chưa có kết quả suy luận. Kiến trúc không tạo dự đoán.'}</div>}
        {trace&&<><div className="cnn-flow-meta">Nhánh {branch} · seed {trace.training_seed}<br/>{trace.num_parameters.toLocaleString('vi-VN')} tham số<br/>{trace.inference_time_ms.toFixed(2)} ms forward có truy vết trên CPU</div>{trace.is_smoke&&<p className="cnn-flow-warning">Checkpoint chạy thử (cấu hình ≤ 2 epoch). Không dùng để kết luận chất lượng nghiên cứu.</p>}<details><summary>Nguồn checkpoint</summary><p className="cnn-flow-checkpoint">{trace.checkpoint}</p></details></>}
        {!experiment&&result?.mode==='inference'&&<><h4>Cùng khung · ba CNN độc lập</h4><div className="cnn-flow-comparison">{BRANCHES.map(b=><div key={b}><button type="button" onClick={()=>setBranch(b)} style={{color:COLORS[b]}}>Nhánh {b}</button><span>{result.traces[b]?showPrediction?result.traces[b].predicted_class:'Đã tính · xem Softmax':'Chưa có kết quả'}</span></div>)}</div>{Object.entries(result.errors).map(([b,message])=><p className="cnn-flow-caption" key={b}>Nhánh {b}: {message}</p>)}</>}
      </aside>
    </div>
    {result&&<p className="cnn-flow-caption cnn-flow-bottom-note">{result.display_note}</p>}
  </div>;
}
