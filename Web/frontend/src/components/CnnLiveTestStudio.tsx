import {useEffect, useRef, useState} from 'react';
import {apiClient} from '../api/client';
import type {CNNLiveTestRequest, CNNLiveTestResponse, CNNRunDetail, DatasetRecord} from '../types/api';
import {PlotView} from './PlotView';
import {bestRateCurve, downloadReportCsv} from '../utils/cnnComparison';

const colors:Record<string,string>={A:'#2563eb',B:'#ea580c',C:'#7c3aed'};
const classes=['QPSK','16QAM','64QAM'] as const;
const pct=(n:number)=>`${(n*100).toFixed(2)}%`;

export function CnnLiveTestStudio({details,datasets=[]}:{details:Partial<Record<'A'|'B'|'C',CNNRunDetail>>;datasets?:DatasetRecord[]}) {
 const [cfg,setCfg]=useState<Omit<CNNLiveTestRequest,'selections'>>({eval_seed:90003,num_payload_symbols:2,
  cp_length:16,num_taps:8,pdp:'uniform',channel_type:'both',snr_mode:'single',snr_db:7.5,
  snr_min_db:-10,snr_max_db:20,snr_step_db:2,total_frames:300,preview_mod_type:'16QAM'});
 const [busy,setBusy]=useState(false),[error,setError]=useState('');
 const [result,setResult]=useState<CNNLiveTestResponse|null>(null);
 const requestId=useRef(0);
 const selections=(['A','B','C'] as const).flatMap(b=>details[b]?.branch_details[b]?.has_checkpoint&&details[b]?.training_seed!=null
  ?[{run_id:details[b]!.run_id,branch:b,training_seed:details[b]!.training_seed!}]:[]);
 const key=JSON.stringify(selections);
 const [source,setSource]=useState<'ram'|'npz'>('ram');
 const [datasetId,setDatasetId]=useState(''),[split,setSplit]=useState<'test'|'all'>('test');
 const [channel,setChannel]=useState(''),[tab,setTab]=useState<'overview'|'branch'|'sample'>('overview');
 const [branch,setBranch]=useState('A');
 const [snapshot,setSnapshot]=useState('');
 const [history,setHistory]=useState<Array<{source:string;seed:number;scores:Record<string,{accuracy:number;macro_f1:number}>}>>([]);
 const inputKey=(config=cfg)=>JSON.stringify({config:{...config,preview_mod_type:undefined},source,datasetId,split,selections});
 const generationKey=inputKey();
 useEffect(()=>{requestId.current++;setError('');setBusy(false);},[key]);
 useEffect(()=>()=>{requestId.current++},[]);
 async function run(seed?:number){const current=++requestId.current;
  const next=seed===undefined?cfg:{...cfg,eval_seed:seed};
  if(seed!==undefined)setCfg(next);
  const submitted=inputKey(next);setBusy(true);setError('');
  try{
   const response=source==='ram'?await apiClient.liveTestCnn({...next,selections}):await apiClient.npzTestCnn({dataset_id:datasetId,split,selections});
   if(current!==requestId.current)return;
   setResult(response);setSnapshot(submitted);setChannel('');
   setHistory(previous=>[{source:response.config_summary.source==='npz'?`NPZ: ${response.config_summary.dataset_name} (${split})`:`RAM: L=${response.config_summary.window_length}, CP=${response.config_summary.cp_length}`,
    seed:response.config_summary.eval_seed,scores:Object.fromEntries(Object.entries(response.branch_metrics).map(([b,m])=>[b,{accuracy:m.accuracy,macro_f1:m.macro_f1}]))},...previous].slice(0,10));
  }catch(e){if(current===requestId.current)setError((e as Error).message)}finally{if(current===requestId.current)setBusy(false)}
 }
 const sample=result?.visual_samples[cfg.preview_mod_type]||result?.visual_sample;
 const metrics=Object.values(result?.branch_metrics||{}).flatMap(r=>channel?(r.per_channel_metrics?.[channel]?[{...r,...r.per_channel_metrics[channel]}]:[]):[r]);
 const availableBranches=['A','B','C'].filter(b=>result?.branch_metrics[b]);
 const selectedBranch=availableBranches.includes(branch)?branch:availableBranches[0];
 const branchMetric=metrics.find(r=>r.branch===selectedBranch);
 const curves=metrics.map(r=>{const points=Object.entries(r.per_snr).sort(([a],[b])=>Number(a)-Number(b));return {type:'scatter',mode:'lines+markers',name:`Nhánh ${r.branch}`,
  x:points.map(([snr])=>Number(snr)),y:points.map(([,m])=>m.accuracy*100),line:{color:colors[r.branch]}}});
 const presets=[{name:'G1 · Ngắn (L=128)',payload:2,cp:16,taps:8},{name:'G2 · Dài (L=512)',payload:8,cp:16,taps:8},
  {name:'G3 · Có ISI (CP=4, 10 tia)',payload:4,cp:4,taps:10},{name:'Khung dài (L=1024)',payload:16,cp:16,taps:8},
  {name:'Ngoài miền train (L=640, CP=6)',payload:10,cp:6,taps:8}];
 const isi=cfg.channel_type!=='awgn'&&cfg.cp_length<cfg.num_taps-1;
 return <section className="card" aria-label="Bộ sinh test trực quan">
  <h3>Bộ sinh test ngẫu nhiên & quan sát trực quan</h3>
  <p>Chấm cùng bộ Test cho A/B/C và quan sát khung thật trong bộ đó. Chọn sinh trực tiếp trong RAM/GPU hoặc dùng tệp .npz đã lưu.</p>
  <label className="form-group">Nguồn dữ liệu Test<select className="form-select" value={source} disabled={busy} onChange={e=>setSource(e.target.value as typeof source)}><option value="ram">Sinh trực tiếp trong RAM/GPU (0 MB trên đĩa)</option><option value="npz">Chọn tệp .npz đã lưu trong kho</option></select></label>
  {source==='ram'?<>
  <div className="sub-tabs" aria-label="Preset cấu hình Test">{presets.map(p=><button type="button" className="btn" key={p.name} disabled={busy} onClick={()=>setCfg({...cfg,num_payload_symbols:p.payload,cp_length:p.cp,num_taps:p.taps})}>{p.name}</button>)}</div>
  <fieldset className="experiment-controls" disabled={busy}><div className="experiment-grid">
   {([['num_payload_symbols','Số ký hiệu Payload',1,32],['cp_length','Độ dài CP',0,32],['num_taps','Số tia Rayleigh',1,16],['total_frames','Số khung sinh mới',150,5000],['eval_seed','Seed bộ test',0,4294967295]] as const).map(([key,label,min,max])=><label key={key} className="form-group"><span className="form-label">{label}</span><input className="form-input" type="number" min={min} max={max} value={cfg[key]} onChange={e=>setCfg({...cfg,[key]:Number(e.target.value)})}/></label>)}
   <label className="form-group">Loại kênh<select className="form-select" value={cfg.channel_type} onChange={e=>setCfg({...cfg,channel_type:e.target.value as typeof cfg.channel_type})}><option value="both">AWGN + Rayleigh</option><option value="rayleigh">Rayleigh</option><option value="awgn">AWGN</option></select></label>
   <label className="form-group">Phân bố trễ PDP<select className="form-select" value={cfg.pdp} onChange={e=>setCfg({...cfg,pdp:e.target.value as typeof cfg.pdp})}><option value="uniform">Đều</option><option value="exponential">Mũ</option></select></label>
   <label className="form-group">Chế độ SNR<select className="form-select" value={cfg.snr_mode} onChange={e=>setCfg({...cfg,snr_mode:e.target.value as typeof cfg.snr_mode})}><option value="single">Một mức SNR bất kỳ</option><option value="sweep">Quét dải SNR</option></select></label>
   {(cfg.snr_mode==='single'?[['snr_db','SNR (dB)']]:[['snr_min_db','SNR đầu (dB)'],['snr_max_db','SNR cuối (dB)'],['snr_step_db','Bước SNR (dB)']]).map(([key,label])=><label key={key} className="form-group">{label}<input className="form-input" type="number" step="any" min={key==='snr_step_db'?0.01:-15} max={key==='snr_step_db'?45:30} value={cfg[key as 'snr_db']} onChange={e=>setCfg({...cfg,[key]:Number(e.target.value)})}/></label>)}
  </div><p>Cửa sổ L = {cfg.num_payload_symbols*64} mẫu · <span className={`status-badge ${isi?'status-warn':'status-pass'}`}>{cfg.channel_type==='awgn'?'AWGN: không đa đường':isi?'Có nhiễu ISI (CP < số tia − 1)':'Không ISI (CP ≥ số tia − 1)'}</span></p>
  <button className="btn" onClick={()=>setCfg({...cfg,eval_seed:crypto.getRandomValues(new Uint32Array(1))[0]})}>Đổi Seed ngẫu nhiên</button>{' '}
  <button className="btn btn-primary" disabled={!selections.length} onClick={()=>run()}>{busy?'Đang sinh & chấm điểm…':'Sinh Bộ Test & Chấm Điểm Ngay'}</button>
  <button className="btn" disabled={busy||!selections.length} onClick={()=>run(crypto.getRandomValues(new Uint32Array(1))[0])}>Đổi Seed & Chấm ngay</button>
  </fieldset>
  </>:<fieldset className="experiment-controls" disabled={busy}><div className="experiment-grid">
   <label>Tệp .npz<select className="form-select" value={datasetId} onChange={e=>setDatasetId(e.target.value)}><option value="">Chọn tệp trong kho</option>{datasets.map(d=><option key={d.dataset_id} value={d.dataset_id}>{d.name} · L={d.window_length}</option>)}</select></label>
   <label>Split<select className="form-select" value={split} onChange={e=>setSplit(e.target.value as typeof split)}><option value="test">test</option><option value="all">all · Toàn bộ khung</option></select></label>
   </div><button className="btn btn-primary" disabled={!datasetId||!selections.length} onClick={()=>run()}>Chấm điểm trên tệp .npz đã chọn</button></fieldset>}
  {result&&generationKey!==snapshot&&<p role="status">Cấu hình đã thay đổi — bấm Chấm để cập nhật. Kết quả dưới đây vẫn thuộc lần chấm trước.</p>}

  {!selections.length&&<p>Chưa có bộ trọng số để chấm. Huấn luyện các nhánh ở Khu vực 1 của tab Nhận dạng CNN.</p>}
  {error&&<p role="alert">{error}</p>}
  {result&&<>
   <p role="status">Đã chấm {result.config_summary.total_frames.toLocaleString('vi-VN')} khung · L={result.config_summary.window_length} · Seed {result.config_summary.eval_seed} · {result.elapsed_ms.toFixed(1)} ms trên {result.device} · {result.config_summary.source==='npz'?'Đọc tệp có sẵn; không ghi lại NPZ.':'0 MB dữ liệu sóng trên đĩa.'}</p>
   <div className="experiment-grid">{Object.values(result.branch_metrics).map(m=><article className="card" key={m.branch} style={{borderColor:colors[m.branch]}}><strong>Nhánh {m.branch}</strong><p>Accuracy {pct(m.accuracy)} · Macro-F1 {pct(m.macro_f1)}</p><small>Suy luận toàn lô: {m.inference_ms.toFixed(1)} ms</small></article>)}</div>
   <button className="btn" onClick={()=>downloadReportCsv('CNN_Live_Test.csv',[
    ['Nhánh','Accuracy','Macro-F1','Lớp','Precision','Recall','F1','Số mẫu','Seed','L','CP','Số tia','SNR','Nguồn','Kênh','Split'],
    ...metrics.flatMap(r=>Object.entries(r.per_class).map(([name,m])=>[r.branch,r.accuracy,r.macro_f1,name,m.precision,m.recall,m.f1,m.support,result.config_summary.eval_seed,result.config_summary.window_length,result.config_summary.cp_length,result.config_summary.num_taps,result.config_summary.snr_list.join(';'),result.config_summary.dataset_name||'RAM/GPU',channel||'all',result.config_summary.split||'all']))])}>Tải bảng kết quả bộ test (CSV)</button>
   <div className="sub-tabs" role="tablist" aria-label="Kết quả Test">{([['overview','So sánh 3 nhánh (A · B · C)'],['branch','Phân tích 1 nhánh'],['sample','Quan sát khung mẫu & BER']] as const).map(([value,label])=><button type="button" role="tab" aria-selected={tab===value} className={`sub-tab-btn ${tab===value?'active':''}`} key={value} onClick={()=>setTab(value)}>{label}</button>)}</div>
   {tab!=='sample'&&<label className="form-group">Bộ lọc kênh<select className="form-select" value={channel} onChange={e=>setChannel(e.target.value)}><option value="">Tất cả</option>{[...new Set(Object.values(result.branch_metrics).flatMap(r=>Object.keys(r.per_channel_metrics||{})))].map(ch=><option key={ch} value={ch}>{ch==='awgn'?'AWGN':'Rayleigh'}</option>)}</select></label>}
   {tab==='overview'&&<>
   {result.config_summary.snr_list.length>1?<PlotView title="Accuracy–SNR trên bộ Test đã chấm" data={[...curves,bestRateCurve(curves)]} layout={{xaxis:{title:'SNR (dB)'},yaxis:{title:'Accuracy (%)',range:[0,100]},shapes:[{type:'line',xref:'paper',x0:0,x1:1,y0:100/3,y1:100/3,line:{dash:'dot'}}],annotations:[{xref:'paper',x:1,y:100/3,text:'Ngẫu nhiên 33,3%',showarrow:false,yshift:12}]}}/>
    :<PlotView title="F1 từng lớp trên bộ Test đã chấm" data={metrics.map(r=>({type:'bar',name:`Nhánh ${r.branch}`,x:classes,y:classes.map(c=>r.per_class[c].f1*100),marker:{color:colors[r.branch]}}))} layout={{barmode:'group',yaxis:{title:'F1 (%)',range:[0,100]}}}/>}
   <div className="experiment-grid">{metrics.map(r=><PlotView key={r.branch} title={`Nhánh ${r.branch} · Ma trận nhầm lẫn chuẩn hóa`} data={[{type:'heatmap',x:classes,y:classes,z:r.confusion_matrix_norm.map(row=>row.map(v=>v*100)),zmin:0,zmax:100,colorscale:[[0,'#f8fafc'],[1,colors[r.branch]]],texttemplate:'%{z:.1f}%'}]} layout={{xaxis:{title:'Dự đoán'},yaxis:{title:'Nhãn thật',autorange:'reversed'}}}/>)}</div>
   <h4>Precision / Recall / F1 · Tất cả nhánh</h4>
   <div className="table-wrap"><table className="data-table"><thead><tr><th>Nhánh</th><th>Lớp</th><th>Precision</th><th>Recall</th><th>F1</th><th>Số mẫu</th></tr></thead><tbody>{metrics.flatMap(r=>Object.entries(r.per_class).map(([c,m])=><tr key={r.branch+c}><td>{r.branch}</td><td>{c}</td><td>{pct(m.precision)}</td><td>{pct(m.recall)}</td><td>{pct(m.f1)}</td><td>{m.support}</td></tr>))}</tbody></table></div>
   </>}
   {tab==='branch'&&<>
   <div className="sub-tabs" role="group" aria-label="Nhánh đang xem"><strong>Nhánh:</strong>{availableBranches.map(b=><button type="button" key={b} aria-pressed={selectedBranch===b} className={`sub-tab-btn ${selectedBranch===b?'active':''}`} style={{color:colors[b]}} onClick={()=>setBranch(b)}>{b}</button>)}</div>
   {branchMetric?<>
    <div className="experiment-grid">
     <article className="card"><strong>Accuracy · Nhánh {selectedBranch}</strong><p>{pct(branchMetric.accuracy)}</p></article>
     <article className="card"><strong>Macro-F1 · Nhánh {selectedBranch}</strong><p>{pct(branchMetric.macro_f1)}</p></article>
     <article className="card"><strong>Thời gian suy luận toàn lô</strong><p>{branchMetric.inference_ms.toFixed(1)} ms</p></article>
    </div>
    <PlotView title={`Nhánh ${selectedBranch} · Ma trận nhầm lẫn chuẩn hóa`} height={460} data={[{type:'heatmap',x:classes,y:classes,z:branchMetric.confusion_matrix_norm.map(row=>row.map(v=>v*100)),zmin:0,zmax:100,colorscale:[[0,'#f8fafc'],[1,colors[selectedBranch]]],texttemplate:'%{z:.1f}%'}]} layout={{xaxis:{title:'Dự đoán'},yaxis:{title:'Nhãn thật',autorange:'reversed'}}}/>
    <PlotView title={`Precision / Recall / F1 từng lớp · Nhánh ${selectedBranch}`} data={(['precision','recall','f1'] as const).map((key,index)=>({type:'bar',name:key==='f1'?'F1':key==='precision'?'Precision':'Recall',x:classes,y:classes.map(c=>branchMetric.per_class[c][key]*100),marker:{color:colors[selectedBranch],opacity:1-index*.25}}))} layout={{barmode:'group',yaxis:{title:'Tỷ lệ (%)',range:[0,100]}}}/>
    <div className="table-wrap"><table className="data-table"><thead><tr><th>Lớp</th><th>Precision</th><th>Recall</th><th>F1</th><th>Số mẫu</th></tr></thead><tbody>{classes.map(c=>{const m=branchMetric.per_class[c];return <tr key={c}><td>{c}</td><td>{pct(m.precision)}</td><td>{pct(m.recall)}</td><td>{pct(m.f1)}</td><td>{m.support}</td></tr>})}</tbody></table></div>
   </>:<p role="status">Nhánh {selectedBranch} chưa có dữ liệu cho kênh đã chọn.</p>}
   </>}
   {tab==='sample'&&<>
   <h3>Quan sát khung thật trong bộ Test đã chấm</h3>
   <small>Bộ lọc kênh chỉ áp dụng cho chỉ số tổng hợp. Kênh của khung minh họa được ghi ngay dưới đây.</small>
   <label className="form-group">Lớp khung mẫu<select className="form-select" value={sample?.modulation||cfg.preview_mod_type} onChange={e=>setCfg({...cfg,preview_mod_type:e.target.value as typeof cfg.preview_mod_type})}>{classes.filter(c=>result.visual_samples[c]).map(c=><option key={c}>{c}</option>)}</select></label>
   {sample&&<>
    <p>Khung #{sample.frame_index+1} · {sample.modulation} · {sample.channel_type.toUpperCase()} · {sample.snr_db} dB · L={sample.window_length}{sample.sampled?' · Đồ thị lấy tối đa 512 điểm; suy luận dùng toàn khung':''}.</p>
    <div className="experiment-grid">
     <PlotView title="A · Dạng sóng I/Q sau bỏ CP" data={(['i','q'] as const).map((k,i)=>({type:'scatter',mode:'lines',name:k.toUpperCase(),x:sample.positions,y:sample.A[k],line:{color:i?'#0ea5e9':colors.A}}))} layout={{xaxis:{title:'Chỉ số mẫu'},yaxis:{title:'Biên độ chuẩn hóa RMS'}}}/>
     {(['B','C'] as const).map(b=>{const reference=b==='C'?sample.reference_constellation:sample.reference_constellation_B;return <PlotView key={b} title={`${b} · ${b==='B'?'Trước cân bằng':'Sau cân bằng LS/ZF'}`} data={[{type:'scatter',mode:'markers',name:'Mẫu thu',x:sample[b].i,y:sample[b].q,marker:{color:colors[b],size:4,opacity:.6}},...(reference?[{type:'scatter',mode:'markers',name:`Chòm sao chuẩn (cùng thang RMS nhánh ${b})`,x:reference.i,y:reference.q,marker:{color:'#111827',symbol:'x',size:9}}]:[])]} layout={{xaxis:{title:'I'},yaxis:{title:'Q',scaleanchor:'x',scaleratio:1}}}/>})}
    </div>
    <p>Bộ thu tham chiếu biết điều chế {sample.modulation}: BER = {sample.traditional_receiver.ber?.toExponential(3)??'N/A'}. {sample.traditional_receiver.note}</p>
    <div className="table-wrap"><table className="data-table"><thead><tr><th>Bộ thu / Nhánh CNN</th><th>Điều chế biết trước / dự đoán</th>{classes.map(c=><th key={c}>P({c})</th>)}<th>BER sau LS/ZF</th></tr></thead><tbody>
     <tr><td>Bộ thu tham chiếu biết nhãn</td><td>{sample.modulation}</td><td colSpan={classes.length}>Nhãn thật · không dùng Softmax</td><td>{sample.traditional_receiver.ber?.toExponential(3)??'N/A'}</td></tr>
     {Object.entries(sample.branch_predictions).map(([b,p])=><tr key={b}><td style={{color:colors[b]}}>Nhánh {b} · CNN + LS/ZF</td><td>{p.predicted_modulation}</td>{classes.map(c=><td key={c}>{pct(p.probabilities[c])}</td>)}<td>{p.ber===null?p.ber_note:p.ber.toExponential(3)}</td></tr>)}</tbody></table></div>
   </>}   </>}
  </>}
  {history.length>0&&<section><h3>Lịch sử test phiên này</h3><div className="table-wrap"><table className="data-table"><thead><tr><th>Nguồn / Kịch bản</th><th>Seed</th><th>Acc A</th><th>Acc B</th><th>Acc C</th><th>Macro-F1 C</th></tr></thead><tbody>{history.map((r,i)=><tr key={i}><td>{r.source}</td><td>{r.seed}</td>{['A','B','C'].map(b=><td key={b}>{r.scores[b]?pct(r.scores[b].accuracy):'—'}</td>)}<td>{r.scores.C?pct(r.scores.C.macro_f1):'—'}</td></tr>)}</tbody></table></div></section>}
 </section>;
}
