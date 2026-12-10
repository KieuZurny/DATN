import {useEffect, useState} from 'react';
import {apiClient} from '../api/client';
import type {CNNBestRun,CNNRunDetail,CNNRunSummary,DatasetRecord,JobRecord,OFDMConfigData,RunRecord,RAMActiveState} from '../types/api';
import type {CnnArea} from './CnnScenarioExperiment';
import {CnnBestRuns} from './CnnBestRuns';
import {CnnComparisonCharts} from './CnnComparisonCharts';
import {CnnFlowView} from './CnnFlowView';
import {PlotView} from './PlotView';
import {bestSoFarTrace} from '../utils/cnnTraining';
import type {Scenario} from './DatasetGenerator';

const branches=['A','B','C'] as const;
type Branch=typeof branches[number];
const scenarios=['TH1','TH2','TH5'] as const;
const names:Record<Scenario,string>={TH1:'G1 · Ngắn không ISI',TH2:'G2 · Dài không ISI',TH5:'G3 · Đa đường có ISI'};
const percent=(v:number)=>`${(v*100).toFixed(2)}%`;
const isActive=(job:JobRecord|null)=>job?.status==='queued'||job?.status==='running';


export function CnnScenarioExperiment({active,area,onRunCompleted,onGoTo,onOpenTestData}:{
 datasets:DatasetRecord[];active:boolean;area:CnnArea;activeConfig:OFDMConfigData;
 onDatasetsChanged:()=>Promise<void>;onRunCompleted:(run:RunRecord)=>void;onGoTo:(area:CnnArea)=>void;
 onOpenTestData:()=>void;
}) {
 const [runs,setRuns]=useState<CNNRunSummary[]>([]),[records,setRecords]=useState<CNNBestRun[]>([]);
 const [selected,setSelected]=useState<Partial<Record<Branch,string>>>({});
 const [details,setDetails]=useState<Partial<Record<Branch,CNNRunDetail>>>({});
 const [branch,setBranch]=useState<Branch>('C'),[scenario,setScenario]=useState<Scenario>('TH1');
 const [channel,setChannel]=useState(''),[archive,setArchive]=useState(false);
 const [epochs,setEpochs]=useState(40),[patience,setPatience]=useState(12),[learningRate,setLearningRate]=useState(0.001),[trainingBranch,setTrainingBranch]=useState('ALL');
 const [preset,setPreset]=useState('gpu_30pct');
 const [seeds,setSeeds]=useState({train_seed:2026,val_seed:80001,test_seed:90001,val_samples:5760,test_samples:5760});
 const [config,setConfig]=useState({samples_per_epoch:24576,batch_size:256,snr_min_db:-10,snr_max_db:22,min_taps:2,max_taps:12});
 const [payloadText,setPayloadText]=useState('2,4,6,8,12,16'),[cpText,setCpText]=useState('4,8,12,16');
 const [job,setJob]=useState<JobRecord|null>(null),[starting,setStarting]=useState(false),[error,setError]=useState('');
 const [ram,setRam]=useState<RAMActiveState|null>(null);
 const [resetBranch,setResetBranch]=useState<Branch>('A');
 const busy=starting||isActive(job);
 const distinct=new Set([seeds.train_seed,seeds.val_seed,seeds.test_seed]).size===3;
 const choices=(b:Branch)=>runs.filter(r=>r.status==='succeeded'&&r.branches.includes(b)&&(archive||r.run_id==='ram_active'));
 const chosenIds=JSON.stringify(branches.map(b=>selected[b]&&choices(b).some(r=>r.run_id===selected[b])?selected[b]:choices(b)[0]?.run_id||''));
 const detail=details[branch],validation=detail?.branch_details[branch];
 const allRecords=runs.flatMap(r=>r.validation_records||[]);
 const currentRecords=allRecords.filter(r=>choices(r.branch).some(run=>run.run_id===r.run_id));
 const scopedBest=(b:Branch)=>{
  const chosenId=JSON.parse(chosenIds)[branches.indexOf(b)];
  const selectedRecord=currentRecords.find(r=>r.branch===b&&r.run_id===chosenId)||records.find(r=>r.branch===b&&r.run_id===chosenId);
  if(!selectedRecord)return undefined;
  const fingerprint=JSON.stringify(selectedRecord.dataset_fingerprints);
  return currentRecords.filter(r=>r.branch===b&&JSON.stringify(r.dataset_fingerprints)===fingerprint)
   .sort((a,c)=>c.worst_macro_f1-a.worst_macro_f1||c.mean_macro_f1-a.mean_macro_f1)[0];
 };
 const testKeys=Object.values(details).map(d=>d.benchmark_protocol
  ?JSON.stringify([d.benchmark_protocol.test_seed,d.benchmark_protocol.test_samples,d.benchmark_protocol.generator_version])
  :JSON.stringify(d.scenario_evaluation?.scenario_datasets));
 const comparable=new Set(testKeys).size<=1;

 useEffect(()=>{let current=true;apiClient.getCapabilities().then(response=>{
  if(current&&response.environment.gpu_available===false){setPreset('cpu_safe');setConfig(previous=>({...previous,samples_per_epoch:6144,batch_size:64}))}
 }).catch(()=>{});return()=>{current=false}},[]);

 useEffect(()=>{if(!active)return;let current=true;
  apiClient.getRamActive().then(state=>{if(!current)return;setRam(state);if(state.protocol)setSeeds(state.protocol)}).catch(e=>{if(current)setError(e.message)});
  apiClient.listCnnRuns().then(response=>{if(!current)return;setRuns(response.items);setRecords(response.best_runs_by_dataset||[]);
   if(job?.status==='succeeded')setSelected({A:'ram_active',B:'ram_active',C:'ram_active'});
  }).catch(e=>{if(current)setError(e.message)});return()=>{current=false};
 },[active,job?.status]);
 useEffect(()=>{let current=true;setDetails({});
  const ids:string[]=JSON.parse(chosenIds);
  Promise.all(ids.map(id=>id?apiClient.getCnnRun(id):null)).then(values=>{if(!current)return;const next:typeof details={};values.forEach((v,i)=>{if(v)next[branches[i]]=v});setDetails(next)}).catch(e=>{if(current)setError(e.message)});
  return()=>{current=false};
 },[chosenIds,job?.status]);
 useEffect(()=>{if(!job||!isActive(job))return;let current=true;
  const timer=window.setTimeout(async()=>{try{const response=await apiClient.getJob(job.job_id);if(current){setJob(response.job);if(response.job.status==='succeeded')onRunCompleted(response.run);if(response.job.error_text)setError(response.job.error_text)}}catch(e){if(current)setError((e as Error).message)}},1200);
  return()=>{current=false;clearTimeout(timer)};
 },[job]);
 async function submit(type:string,payload:Record<string,unknown>){setStarting(true);setError('');try{setJob((await apiClient.createJob(type,payload)).job)}catch(e){setError((e as Error).message)}finally{setStarting(false)}}
 async function train(){await submit('cnn_train',{training_mode:'dynamic',branch:trainingBranch,epochs,early_stopping_patience:patience,learning_rate:learningRate,preset,...seeds,
  dynamic_config:{...config,payload_symbols_choices:payloadText.split(',').map(v=>v.trim()).filter(Boolean).map(Number),cp_choices:cpText.split(',').map(v=>v.trim()).filter(Boolean).map(Number)}})}
 const selections=branches.flatMap(b=>details[b]?.branch_details[b]?.has_checkpoint&&details[b]?.training_seed!=null?[{run_id:details[b]!.run_id,branch:b,training_seed:details[b]!.training_seed!}]:[]);
 const runPicker=<div className="experiment-grid">{branches.map(b=><label key={b} className="form-group"><span className="form-label">Lượt huấn luyện nhánh {b}</span><select className="form-select" value={JSON.parse(chosenIds)[branches.indexOf(b)]} disabled={busy} onChange={e=>setSelected({...selected,[b]:e.target.value})}><option value="">Chưa có checkpoint</option>{choices(b).map((r,i)=><option key={r.run_id} value={r.run_id}>{r.storage==='ram'?'Sinh trong RAM':r.training_mode==='dynamic'?'Sinh động cũ':'Dataset tĩnh'} · Lần train {choices(b).length-i}{r.benchmark_protocol?` · Val ${r.benchmark_protocol.val_seed}`:''}</option>)}</select></label>)}</div>;
 const memoryRecord=scopedBest(branch);
 const chartData=validation?[
  ...scenarios.map((s,i)=>({type:'scatter',mode:'lines+markers',name:detail?.storage==='ram'?names[s]:s,x:validation.history.map(h=>h.epoch),y:validation.history.map(h=>{const v=h[`${s}_val_macro_f1`];return typeof v==='number'?v*100:null}),line:{color:['#2563eb','#ea580c','#7c3aed'][i]}})),
  {type:'scatter',mode:'lines+markers',name:'Thấp nhất (điểm chọn)',x:validation.history.map(h=>h.epoch),y:validation.history.map(h=>typeof h.val_macro_f1_worst==='number'?h.val_macro_f1_worst*100:null),line:{color:'#dc2626',dash:'dash'}},
  bestSoFarTrace(validation.history),
  ...(memoryRecord?[{type:'scatter',mode:'lines',name:'Cao nhất qua các lần train cùng bộ Validation',x:[validation.history[0]?.epoch,validation.history[validation.history.length-1]?.epoch],y:[memoryRecord.worst_macro_f1*100,memoryRecord.worst_macro_f1*100],line:{color:'#0f172a',dash:'dot'}}]:[])
 ]:[];
 return <>
  {error&&<p role="alert">{error}</p>}
  {job&&<section className="card" role="status"><progress max={1} value={job.progress_ratio??0}/><p>{job.current_step}</p>{isActive(job)&&<button className="btn" onClick={async()=>{try{setJob((await apiClient.cancelJob(job.job_id)).job)}catch(e){setError((e as Error).message)}}}>Hủy tác vụ</button>}</section>}
  {(area==='train'||area==='dataset')&&<>
   <section className="card"><h3>Huấn luyện sinh động trên RAM/GPU</h3>
    <div className="experiment-grid">{[
     ['Luồng học (Train)',`${config.samples_per_epoch.toLocaleString('vi-VN')} khung mới/epoch · vừa sinh vừa xóa · 0 MB dữ liệu sóng trên ổ cứng`],
     ['Thi thử định kỳ (Validation)',`${seeds.val_samples.toLocaleString('vi-VN')} khung đa cấu hình cố định · Val Seed ${seeds.val_seed} · đo cuối mỗi epoch để chọn best.pt`],
     ['Thi chuẩn đối chiếu (Benchmark Test)',`${seeds.test_samples.toLocaleString('vi-VN')} khung độc lập · Test Seed ${seeds.test_seed} · cùng đề cho A/B/C`]
    ].map(([title,text])=><article key={title} className="card"><strong>{title}</strong><p>{text}</p></article>)}</div>
    <div className="experiment-grid">{branches.map(b=>{const s=ram?.branches[b];return <p key={b}><strong>Nhánh {b}</strong>: {s?.has_weights?<>đã học {s.total_epochs} epoch ({s.total_frames_seen.toLocaleString('vi-VN')} khung) · best.pt tại epoch {s.best_epoch??'—'} · Val Macro-F1 {s.best_macro_f1==null?'—':percent(s.best_macro_f1)}</>:'Chưa có trọng số; khởi tạo từ cùng bộ gốc khi train lần đầu.'}</p>})}</div>
    <fieldset className="experiment-controls" disabled={busy}><div className="experiment-grid">
     <label className="form-group">Nhánh huấn luyện<select className="form-select" value={trainingBranch} onChange={e=>setTrainingBranch(e.target.value)}><option value="ALL">Cả 3 nhánh (A → B → C)</option>{branches.map(b=><option key={b}>{b}</option>)}</select></label>
     <label className="form-group">Chế độ tải phần cứng<select className="form-select" value={preset} onChange={e=>{setPreset(e.target.value);if(e.target.value!=='custom')setConfig({...config,samples_per_epoch:e.target.value==='cpu_safe'?6144:24576,batch_size:e.target.value==='cpu_safe'?64:256})}}><option value="gpu_30pct">Tối ưu GPU ~30% VRAM · 24.576/epoch · Batch 256</option><option value="cpu_safe">Nhẹ / CPU · 6.144/epoch · Batch 64</option><option value="custom">Tùy chỉnh thủ công</option></select></label>
     <label className="form-group">Số epoch tối đa<input className="form-input" type="number" min={1} value={epochs} onChange={e=>setEpochs(Number(e.target.value))}/></label>
     <label className="form-group">Patience (dừng sớm)<input className="form-input" type="number" min={1} max={100} value={patience} onChange={e=>setPatience(Number(e.target.value))}/></label>
    </div><p>Tối đa {(config.samples_per_epoch*epochs).toLocaleString('vi-VN')} khung OFDM mỗi nhánh · AdamW (wd=1e-4) · CosineAnnealingLR · Label Smoothing 0.05 · Batch hiệu dụng {config.batch_size} (micro-batch GPU tối đa 128).</p>
    <details><summary>Cấu hình Khóa Seed & Miền Vật Lý (Nâng cao)</summary><div className="experiment-grid">
     {(Object.keys(seeds) as Array<keyof typeof seeds>).map((k,i)=><label key={k}>{['Train Seed','Validation Seed','Test Seed','Số mẫu Validation','Số mẫu Test'][i]}<input className="form-input" type="number" min={k.endsWith('samples')?288:0} step={k.endsWith('samples')?288:1} disabled={Boolean(ram?.protocol)&&k!=='train_seed'} value={seeds[k]} onChange={e=>setSeeds({...seeds,[k]:Number(e.target.value)})}/></label>)}
     <label>Learning Rate<input className="form-input" type="number" step="0.0001" min={0.00001} max={0.1} value={learningRate} onChange={e=>setLearningRate(Number(e.target.value))}/></label>
     {(Object.keys(config) as Array<keyof typeof config>).map((k,i)=><label key={k}>{['Số khung/epoch','Batch size','SNR thấp nhất (dB)','SNR cao nhất (dB)','Số tia nhỏ nhất','Số tia lớn nhất'][i]}<input className="form-input" type="number" value={config[k]} onChange={e=>{setPreset('custom');setConfig({...config,[k]:Number(e.target.value)})}}/></label>)}
     <label>Các mức Payload<input className="form-input" value={payloadText} onChange={e=>setPayloadText(e.target.value)}/></label><label>Các độ dài CP<input className="form-input" value={cpText} onChange={e=>setCpText(e.target.value)}/></label>
    </div><p><button type="button" className="btn btn-sm" onClick={()=>{
     const rand=()=>Math.floor(crypto.getRandomValues(new Uint32Array(1))[0]%900000)+1000;
     if(ram?.protocol){
      let nextTrain=rand();
      while(nextTrain===seeds.val_seed||nextTrain===seeds.test_seed)nextTrain=rand();
      setSeeds({...seeds,train_seed:nextTrain});
     }else{
      const s=new Set<number>();while(s.size<3)s.add(rand());
      const [t,v,te]=[...s];setSeeds({...seeds,train_seed:t,val_seed:v,test_seed:te});
     }
    }}>{ram?.protocol?'Đổi Train Seed ngẫu nhiên':'Đổi 3 Seed ngẫu nhiên'}</button></p><p>Số mẫu Validation/Test là bội 288. Seed và ngân sách benchmark được khóa tự động khi đã có trọng số. Đổi SNR/Payload/CP/LR chỉ thay phiên train, không xóa mô hình.</p>
    <label>Nhánh cần xóa<select className="form-select" value={resetBranch} onChange={e=>setResetBranch(e.target.value as Branch)}>{branches.map(b=><option key={b}>{b}</option>)}</select></label>
    <button type="button" className="btn" disabled={busy||!ram?.branches[resetBranch].has_weights} onClick={async()=>{
     if(!window.confirm(`Xóa toàn bộ trọng số và lịch sử nhánh ${resetBranch}? Nhánh này sẽ train lại từ bộ gốc. Các nhánh khác được giữ nguyên.`))return;
     try{setRam(await apiClient.resetRamBranch(resetBranch));const listRes=await apiClient.listCnnRuns();setRuns(listRes.items);setRecords(listRes.best_runs_by_dataset||[]);setDetails({})}catch(e){setError((e as Error).message)}
    }}>Xóa trọng số nhánh để train lại từ đầu</button></details>
    {!distinct&&<p role="alert">Train Seed, Validation Seed và Test Seed phải khác nhau để đảm bảo độc lập dữ liệu.</p>}
    <button className="btn btn-primary" disabled={!distinct||!Number.isInteger(epochs)||epochs<1} onClick={train}>{branches.some(b=>(trainingBranch==='ALL'||trainingBranch===b)&&ram?.branches[b].has_weights)?`Huấn luyện thêm (+${epochs} epoch)`:'Bắt đầu huấn luyện'}</button>
    </fieldset><p className="card-subtitle">Chỉ lưu trọng số, seed, cấu hình, lịch sử và chỉ số tổng hợp. Đỉnh bộ nhớ tensor GPU đo thực tế, chưa gồm CUDA context; không bảo đảm chất lượng hoặc mức VRAM cố định.</p>
   </section>
   <CnnBestRuns records={branches.flatMap(b=>scopedBest(b)?[scopedBest(b)!]:[])} runs={runs} disabled={busy} onSelect={r=>{setBranch(r.branch);setSelected({...selected,[r.branch]:r.run_id})}}/>
  </>}
  {(area==='train'||area==='dataset'||area==='compare'||area==='flow')&&<section className="card"><h3>Checkpoint đang chọn</h3>
   <label><input type="checkbox" checked={archive} onChange={e=>setArchive(e.target.checked)}/> Mở kho checkpoint cũ (giữ nguyên cấu hình và báo cáo gốc)</label>
   {runPicker}<label>Nhánh quan sát<select className="form-select" value={branch} onChange={e=>setBranch(e.target.value as Branch)}>{branches.map(b=><option key={b}>{b}</option>)}</select></label>
   {detail?.benchmark_protocol&&<p>Validation Seed {detail.benchmark_protocol.val_seed} · {detail.benchmark_protocol.val_samples} khung · Test Seed {detail.benchmark_protocol.test_seed} · {detail.benchmark_protocol.test_samples} khung.</p>}
   {validation&&<p>Nhánh {branch} · best.pt tại epoch {validation.best_epoch} · {(validation.total_generated_frames||0).toLocaleString('vi-VN')} khung đã học · Đỉnh bộ nhớ tensor GPU {(validation.peak_vram_mb||0).toFixed(1)} MiB.</p>}
   {(area==='train'||area==='dataset')&&validation&&<details><summary>Đường cong huấn luyện nhánh {branch}</summary>
    <p>Train Loss đo trên dòng khung mới; Validation Macro-F1 đo trên cùng bộ RAM cố định cuối mỗi epoch.</p>
    <div className="experiment-grid"><PlotView title={`Validation Macro-F1 · Nhánh ${branch}`} data={chartData} layout={{xaxis:{title:'Epoch'},yaxis:{title:'Macro-F1 (%)',range:[0,100]},shapes:validation.best_epoch?[{type:'line',x0:validation.best_epoch,x1:validation.best_epoch,y0:0,y1:100,line:{dash:'dot'}}]:[]}}/>
    <PlotView title={`Loss · Nhánh ${branch}`} data={['train','val'].map((s,i)=>({type:'scatter',mode:'lines+markers',name:s==='train'?'Train Loss':'Validation Loss',x:validation.history.map(h=>h.epoch),y:validation.history.map(h=>h[s==='train'?'train_loss':'val_loss']),line:{color:['#2563eb','#7c3aed'][i]}}))} layout={{xaxis:{title:'Epoch'},yaxis:{title:'Cross-Entropy Loss'}}}/></div>
   </details>}
  </section>}
  {area==='compare'&&<><div className="sub-tabs"><button className="sub-tab-btn active">Bảng điểm Test chuẩn cố định</button><button className="sub-tab-btn" onClick={onOpenTestData}>Bộ sinh Test trực quan</button></div>
   {<section className="card"><h3>Bảng điểm bộ Test chuẩn cố định</h3>
    <table className="data-table"><thead><tr><th>Nhánh</th>{scenarios.map(s=><th key={s}>{detail?.storage==='ram'?names[s]:s}</th>)}</tr></thead><tbody>{branches.map(b=><tr key={b}><th>{b}</th>{scenarios.map(s=>{const row=details[b]?.scenario_evaluation?.results.find(r=>r.scenario===s&&r.branch===b&&r.seed===details[b]?.training_seed);return <td key={s}>{row?`Accuracy ${percent(row.accuracy)} · F1 ${percent(row.macro_f1)}`:'—'}</td>})}</tr>)}</tbody></table>
    <button className="btn" disabled={busy||!detail} onClick={()=>submit('cnn_evaluate',{target_run_id:detail?.run_id,split:'test'})}>Chấm lại cùng Test Seed</button>
    {comparable?<CnnComparisonCharts details={details} branch={branch} scenario={scenario} channel={channel} busy={busy} onBranchChange={setBranch} onScenarioChange={setScenario} onChannelChange={setChannel} onBenchmark={()=>submit('cnn_benchmark',{selections})}/>
     :<p role="alert">Các checkpoint đang dùng bộ Test chuẩn khác nhau. Chọn cùng Test Seed, số mẫu và phiên bản benchmark để đối chiếu các đồ thị. Bộ sinh Test trực quan vẫn có thể chấm công bằng trên cùng lô khung mới.</p>}
   </section>}
  </>}
  {area==='flow'&&<CnnFlowView datasets={[]} runs={runs} experiment={{branch,scenario,detail,onBranchChange:setBranch,onScenarioChange:setScenario,onGoTo:()=>onGoTo('train')}}/>}
 </>;
}
