import { useEffect, useRef, useState } from 'react';
import { apiClient } from '../api/client';
import type {
  CNNBestRun, CNNReceiverCompareResponse, CNNRunDetail, CNNRunSummary, DatasetRecord, JobRecord, OFDMConfigData, RunRecord,
} from '../types/api';
import { CnnFlowView } from './CnnFlowView';
import { DatasetGenerator, SCENARIOS, type Scenario } from './DatasetGenerator';
import { PlotView } from './PlotView';
import { CnnComparisonCharts } from './CnnComparisonCharts';
import { formatChannel } from '../utils/labels';
import { bestRunRecord, bestSoFarTrace, compareValidation } from '../utils/cnnTraining';
import { CnnBestRuns } from './CnnBestRuns';

const scenarios = SCENARIOS;
const branches = ['A', 'B', 'C'] as const;
export type CnnArea = 'dataset' | 'train' | 'compare' | 'flow';
type Branch = typeof branches[number];
type DatasetIds = Record<Scenario, string>;
type RunSelection = Partial<Record<Branch, CNNRunDetail>>;
const running = (job?: JobRecord | null) => job?.status === 'queued' || job?.status === 'running';
const percent = (value: number) => `${(100 * value).toFixed(1)}%`;

export function CnnScenarioExperiment({
  datasets, active, area, activeConfig, onDatasetsChanged, onRunCompleted, onGoTo,
}: {
  datasets: DatasetRecord[];
  active: boolean;
  area: CnnArea;
  activeConfig: OFDMConfigData;
  onDatasetsChanged: () => Promise<void>;
  onRunCompleted: (run: RunRecord) => void;
  onGoTo: (area: CnnArea) => void;
}) {
  const [ids, setIds] = useState<DatasetIds>({ TH1: '', TH2: '', TH5: '' });
  const [branch, setBranch] = useState<Branch>('A');
  const [epochLimit, setEpochLimit] = useState(50);
  const [job, setJob] = useState<JobRecord | null>(null);
  const [starting, setStarting] = useState(false);
  const [runs, setRuns] = useState<CNNRunSummary[]>([]);
  const [bestRuns, setBestRuns] = useState<CNNBestRun[]>([]);
  const [bestByDataset, setBestByDataset] = useState<CNNBestRun[]>([]);
  const previousBest = useRef<CNNBestRun[] | null>(null);
  const [recordNotice, setRecordNotice] = useState('');
  const [selectedRuns, setSelectedRuns] = useState<Partial<Record<Branch, string>>>({});
  const [details, setDetails] = useState<RunSelection>({});
  const [runRecords, setRunRecords] = useState<Partial<Record<Branch, RunRecord>>>({});
  const [error, setError] = useState('');
  const [scenario, setScenario] = useState<Scenario>('TH1');
  const [source, setSource] = useState<'dataset' | 'simulate'>('dataset');
  const [frameId, setFrameId] = useState(1);
  const [modulation, setModulation] = useState('16QAM');
  const [simChannel, setSimChannel] = useState('rayleigh');
  const [snr, setSnr] = useState(10);
  const [recognizing, setRecognizing] = useState(false);
  const [recognition, setRecognition] = useState<CNNReceiverCompareResponse | null>(null);
  const [channelFilter, setChannelFilter] = useState('');

  const datasetByScenario = Object.fromEntries(scenarios.map((name) =>
    [name, datasets.find((dataset) => dataset.dataset_id === ids[name])])) as Record<Scenario, DatasetRecord | undefined>;
  const canTrain = scenarios.every((name) => datasetByScenario[name]) && new Set(Object.values(ids)).size === 3;
  const matching = (name: Branch) => runs.filter((run) => run.status === 'succeeded' && run.branches.includes(name)
    && scenarios.every((key) => run.scenario_dataset_ids?.[key] === ids[key]));
  const scopedBest = (name: Branch) => bestByDataset.find((record) => record.branch === name
    && scenarios.every((key) => record.scenario_dataset_ids[key] === ids[key]));
  const runLabel = (run: CNNRunSummary, name: Branch) => {
    const chronological = runs.filter((r) => r.branches.includes(name)).slice().reverse();
    const record = bestRunRecord(run, name);
    return `Lần train ${chronological.findIndex((r) => r.run_id === run.run_id) + 1}`
      + (record ? ` · F1 thấp nhất ${percent(record.worst_macro_f1)}` : '');
  };
  const runIds = JSON.stringify(branches.map((name) => {
    const choices = matching(name);
    const run = choices.find((r) => r.run_id === selectedRuns[name])
      || choices.find((r) => r.run_id === scopedBest(name)?.run_id) || choices[0];
    return { run_id: run?.run_id || '', training_seed: bestRunRecord(run, name)?.training_seed };
  }));
  const selectedDetail = details[branch];
  const selectedData = datasetByScenario[scenario];
  const availableSimChannels = Object.keys(selectedData?.summary.channel_counts || {});
  const effectiveSimChannel = availableSimChannels.includes(simChannel)
    ? simChannel
    : (availableSimChannels.includes('rayleigh') ? 'rayleigh' : (availableSimChannels[0] || 'rayleigh'));
  const validation = selectedDetail?.branch_details[branch];
  const busy = starting || running(job);
  const completedJobKey = job?.status === 'succeeded' ? job.job_id : '';

  useEffect(() => {
    if (!active) return;
    let current = true;
    apiClient.listCnnRuns().then(({ items, best_runs = [], best_runs_by_dataset = [] }) => {
      if (!current) return;
      setRuns(items.filter((run) => run.scenario_dataset_ids));
      setBestRuns(best_runs);
      setBestByDataset(best_runs_by_dataset);
      if (previousBest.current !== null) {
        const improved = best_runs.filter((record) => {
          const previous = previousBest.current?.find((r) => r.branch === record.branch);
          return !previous || compareValidation(record, previous) < 0;
        });
        if (improved.length) setRecordNotice(improved.map((r) =>
          `Nhánh ${r.branch} đạt kết quả cao nhất mới: F1 thấp nhất ${percent(r.worst_macro_f1)}`).join(' · '));
      }
      previousBest.current = best_runs;
    }).catch((err: Error) => { if (current) setError(err.message); });
    return () => { current = false; };
  }, [active, job?.status]);

  useEffect(() => {
    setDetails({});
    setRunRecords({});
    setRecognition(null);
    let current = true;
    const selections: Array<{ run_id: string; training_seed?: number }> = JSON.parse(runIds);
    Promise.all(selections.map(async ({ run_id: id, training_seed }) => id ? Promise.all([
      apiClient.getCnnRun(id, training_seed),
      id.startsWith('fs_cnn_') ? Promise.resolve(undefined) : apiClient.getRun(id),
    ]) : undefined)).then((results) => {
      if (!current) return;
      const nextDetails: RunSelection = {};
      const nextRecords: Partial<Record<Branch, RunRecord>> = {};
      results.forEach((result, index) => {
        if (!result) return;
        nextDetails[branches[index]] = result[0];
        if (result[1]) nextRecords[branches[index]] = result[1];
      });
      setDetails(nextDetails);
      setRunRecords(nextRecords);
    }).catch((err: Error) => { if (current) setError(err.message); });
    return () => { current = false; };
  }, [runIds, completedJobKey]);

  useEffect(() => {
    if (!job || !running(job)) return;
    let current = true;
    let timer: number;
    const poll = async () => {
      try {
        const result = await apiClient.getJob(job.job_id);
        if (!current) return;
        setJob(result.job);
        if (result.job.error_text) setError(result.job.error_text);
      } catch (err) {
        if (current) {
          setError((err as Error).message);
          timer = window.setTimeout(poll, 1500);
        }
      }
    };
    timer = window.setTimeout(poll, 1200);
    return () => { current = false; window.clearTimeout(timer); };
  }, [job]);

  async function start(evaluation = false, allBranches = false) {
    setError('');
    setStarting(true);
    try {
      const response = evaluation
        ? await apiClient.createJob('cnn_evaluate', { target_run_id: selectedDetail?.run_id, split: 'test' })
        : await apiClient.createJob('cnn_train', {
          scenario_dataset_ids: ids, branch: allBranches ? 'ALL' : branch, seed: 2026, epochs: epochLimit,
        });
      setJob(response.job);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setStarting(false);
    }
  }

  async function recognize() {
    if (!selectedDetail || !selectedData) return;
    setError('');
    setRecognition(null);
    setRecognizing(true);
    try {
      setRecognition(await apiClient.compareReceiver({
        source_mode: source, dataset_id: selectedData.dataset_id, frame_id: frameId,
        mod_type: modulation, snr_db: snr, seed: selectedData.seed ?? 2026,
        channel_type: effectiveSimChannel,
        run_id: selectedDetail.run_id, training_seed: selectedDetail.training_seed ?? undefined,
        branch, selected_only: true,
      }));
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setRecognizing(false);
    }
  }

  async function benchmark() {
    setError('');
    setStarting(true);
    try {
      const selections = branches.flatMap((name) => {
        const detail = details[name];
        return detail?.branch_details[name]?.has_checkpoint && detail.training_seed !== null
          ? [{ run_id: detail.run_id, branch: name, training_seed: detail.training_seed }] : [];
      });
      const response = await apiClient.createJob('cnn_benchmark', { selections });
      setJob(response.job);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setStarting(false);
    }
  }

  const report = runRecords[branch]?.artifacts?.find((item) => item.name === 'scenario_evaluation.csv');
  const recentExperiment = runs.find((run) => run.status === 'succeeded'
    && scenarios.every((key) => run.scenario_dataset_ids?.[key]));

  const runPicker = (
      <div className="experiment-grid">
        {branches.map((name) => <label key={name} className="form-group">
          <span className="form-label">Lượt huấn luyện nhánh {name}</span>
          <select className="form-select" value={matching(name).some((run) => run.run_id === selectedRuns[name])
            ? selectedRuns[name] : ''} disabled={recognizing}
            onChange={(event) => setSelectedRuns((previous) => ({ ...previous, [name]: event.target.value }))}>
            <option value="">{matching(name).length ? 'Tự chọn kết quả tốt nhất' : 'Chưa có kết quả'}</option>
            {matching(name).map((run) => <option key={run.run_id} value={run.run_id}>
              {runLabel(run, name)}
            </option>)}
          </select>
        </label>)}
      </div>
  );

  return <>
    <div hidden={area !== 'dataset'}>
      <DatasetGenerator scenarioOnly activeConfig={activeConfig} onDatasetsChanged={onDatasetsChanged}
        onCreated={(run, key) => {
          onRunCompleted(run);
          const id = run.dataset_id;
          if (key && id) setIds((previous) => ({ ...previous, [key]: id }));
        }} />
    </div>
    {area === 'dataset' && <section className="card">
      <h3>Bộ dữ liệu dùng cho TH1, TH2 và TH5</h3>
      <p>Mỗi dataset chứa đủ nhánh A, B và C. Chọn đúng ba bộ để dùng xuyên suốt các khu vực CNN.</p>
      <fieldset className="experiment-controls" disabled={busy}>
        {recentExperiment?.scenario_dataset_ids && <button type="button" className="btn"
          onClick={() => {
            const previous = recentExperiment.scenario_dataset_ids;
            setIds({ TH1: previous?.TH1 || '', TH2: previous?.TH2 || '', TH5: previous?.TH5 || '' });
          }}>Dùng lại bộ dữ liệu của lượt gần nhất</button>}
        <div className="experiment-grid">
          {scenarios.map((name) => {
            const data = datasetByScenario[name];
            return <div key={name}>
              <label className="form-group">
                <span className="form-label">Dataset {name}</span>
                <select className="form-select" value={data ? ids[name] : ''}
                  onChange={(event) => setIds((previous) => ({ ...previous, [name]: event.target.value }))}>
                  <option value="">Chọn dataset</option>
                  {datasets.map((item) => <option key={item.dataset_id} value={item.dataset_id}>
                    {item.name}
                  </option>)}
                </select>
              </label>
              {data && <p className="card-subtitle">
                FFT {data.config.nfft} · CP {data.config.cp_length} · Payload {data.config.num_payload_symbols} · L={data.window_length}
                <br />Train / Validation / Test: {data.summary.split_counts.train} / {data.summary.split_counts.val} / {data.summary.split_counts.test}
              </p>}
            </div>;
          })}
        </div>
      </fieldset>
      <button type="button" className="btn btn-primary" disabled={!canTrain} onClick={() => onGoTo('train')}>
        Sang Khu vực 2: Huấn luyện
      </button>
    </section>}
    {(area === 'train' || area === 'compare') && <>
      {recordNotice && <p role="status" className="banner">{recordNotice}</p>}
      <CnnBestRuns records={bestRuns} runs={runs} disabled={busy || recognizing} onSelect={(record) => {
        setIds({ TH1: record.scenario_dataset_ids.TH1!, TH2: record.scenario_dataset_ids.TH2!, TH5: record.scenario_dataset_ids.TH5! });
        setBranch(record.branch);
        setSelectedRuns((previous) => ({ ...previous, [record.branch]: record.run_id }));
        setRecognition(null);
        onGoTo('train');
      }} />
    </>}
    {area === 'train' && <>
    <section className="card">
      <h3>Huấn luyện CNN qua ba kịch bản</h3>
      <p>Các batch TH1, TH2 và TH5 luân phiên cập nhật cùng một CNN của nhánh được chọn.</p>
      <p className="card-subtitle">{scenarios.map((key) => `${key}: ${datasetByScenario[key]?.name || 'chưa chọn'}`).join(' · ')}</p>
      <button type="button" className="btn btn-sm" onClick={() => onGoTo('dataset')}>Chọn dataset ở Khu vực 1</button>
      <fieldset className="experiment-controls" disabled={busy || recognizing}>
        <div className="experiment-grid">
          <label className="form-group"><span className="form-label">Nhánh CNN</span>
            <select className="form-select" value={branch}
              onChange={(event) => { setBranch(event.target.value as Branch); setRecognition(null); }}>
              {branches.map((name) => <option key={name}>{name}</option>)}
            </select>
          </label>
          <label className="form-group"><span className="form-label">Số epoch tối đa</span>
            <input className="form-input" type="number" min={1} value={epochLimit}
              onChange={(event) => setEpochLimit(Number(event.target.value))} />
          </label>
        </div>
        <button type="button" className="btn btn-primary"
          disabled={!canTrain || !Number.isInteger(epochLimit) || epochLimit < 1}
          onClick={() => start()}>Huấn luyện nhánh {branch}</button>
        <button type="button" className="btn" style={{ marginLeft: 8 }}
          disabled={!canTrain || !Number.isInteger(epochLimit) || epochLimit < 1}
          onClick={() => start(false, true)}>Huấn luyện cả 3 nhánh</button>
        <p className="card-subtitle">Huấn luyện cả ba nhánh sẽ lần lượt chạy A → B → C trên cùng bộ dữ liệu,
          tối đa {epochLimit} epoch mỗi nhánh. Mỗi nhánh lưu checkpoint và cập nhật kỷ lục riêng.</p>
      </fieldset>
    </section>

    <section className="card">
      <h3>Checkpoint và đường cong huấn luyện</h3>
      {runPicker}
      {validation?.best_epoch && <p>
        Nhánh {branch} · checkpoint epoch {validation.best_epoch}
        {validation.best_validation_by_scenario && scenarios.map((key) =>
          ` · ${key}: ${percent(validation.best_validation_by_scenario![key].macro_f1)} validation`)}
      </p>}
      {validation && validation.history.length > 0 && (
        <details style={{ marginBottom: 12 }}>
          <summary style={{ cursor: 'pointer', fontWeight: 600, color: '#1e293b', marginBottom: 8 }}>
            Đường cong huấn luyện nhánh {branch} ({validation.history.length} epoch · lưu best.pt tại epoch {validation.best_epoch})
          </summary>
          <div className="experiment-grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 320px), 1fr))', gap: 12 }}>
            <PlotView
              title={`Validation Macro-F1 theo kịch bản · Nhánh ${branch}`}
              height={310}
              exportFilename={`CNN_${branch}_Validation_Macro_F1`}
              data={[
                ...scenarios.map((sc, idx) => ({
                  type: 'scatter',
                  mode: 'lines+markers',
                  name: `${sc} Val F1`,
                  x: validation.history.map((h) => h.epoch),
                  y: validation.history.map((h) => {
                    const v = h[`${sc}_val_macro_f1` as const];
                    return typeof v === 'number' ? Number((v * 100).toFixed(2)) : null;
                  }),
                  line: { color: ['#2563eb', '#059669', '#ea580c'][idx], width: 2 },
                  marker: { size: 5 },
                })),
                {
                  type: 'scatter',
                  mode: 'lines+markers',
                  name: 'Thấp nhất (điểm chọn)',
                  x: validation.history.map((h) => h.epoch),
                  y: validation.history.map((h) =>
                    typeof h.val_macro_f1_worst === 'number' ? Number((h.val_macro_f1_worst * 100).toFixed(2)) : null
                  ),
                  line: { color: '#dc2626', width: 2.5, dash: 'dash' },
                  marker: { size: 6 },
                },
                bestSoFarTrace(validation.history),
                ...(scopedBest(branch) ? [{
                  type: 'scatter', mode: 'lines',
                  name: `Cao nhất qua các lần train: ${percent(scopedBest(branch)!.worst_macro_f1)}`,
                  x: [validation.history[0].epoch, validation.history[validation.history.length - 1].epoch],
                  y: [scopedBest(branch)!.worst_macro_f1 * 100, scopedBest(branch)!.worst_macro_f1 * 100],
                  line: { color: '#0f172a', width: 2, dash: 'dot' },
                  hovertemplate: 'Kỷ lục trên cùng bộ dữ liệu: %{y:.2f}%<extra></extra>',
                }] : []),
              ]}
              layout={{
                margin: { t: 64 },
                xaxis: { title: 'Epoch' },
                yaxis: { title: 'Macro-F1 (%)', range: [0, 100] },
                shapes: validation.best_epoch
                  ? [{
                      type: 'line',
                      x0: validation.best_epoch,
                      x1: validation.best_epoch,
                      y0: 0,
                      y1: 100,
                      line: { color: '#64748b', width: 1.5, dash: 'dot' },
                    }]
                  : [],
              }}
            />
            <PlotView
              title={`Hàm mất mát (Loss) · Nhánh ${branch}`}
              height={260}
              data={[
                {
                  type: 'scatter',
                  mode: 'lines+markers',
                  name: 'Train Loss',
                  x: validation.history.map((h) => h.epoch),
                  y: validation.history.map((h) => h.train_loss),
                  line: { color: '#2563eb', width: 2 },
                  marker: { size: 5 },
                },
                {
                  type: 'scatter',
                  mode: 'lines+markers',
                  name: 'Val Loss (TB 3 kịch bản)',
                  x: validation.history.map((h) => h.epoch),
                  y: validation.history.map((h) => h.val_loss),
                  line: { color: '#7c3aed', width: 2, dash: 'dash' },
                  marker: { size: 5 },
                },
              ]}
              layout={{
                xaxis: { title: 'Epoch' },
                yaxis: { title: 'Cross-Entropy Loss' },
              }}
            />
          </div>
          <p className="card-subtitle">Đường tím: F1 thấp nhất tốt nhất đến mỗi epoch của lần đang xem.
            Đường ngang: kỷ lục qua các lần train trên cùng bộ dataset. Đường dọc: epoch lưu checkpoint.</p>
        </details>
      )}
      <button type="button" className="btn" onClick={() => onGoTo('compare')}>
        Xem kết quả kiểm thử ở Khu vực 3
      </button>
    </section>
    </>}

    {area === 'compare' && (
    <section className="card">
      <h3>Kết quả kiểm thử trên ba kịch bản</h3>
      {runPicker}
      <div className="table-wrap"><table className="data-table" aria-label="Kết quả kiểm thử theo nhánh và kịch bản">
        <thead><tr><th scope="col">Checkpoint</th>{scenarios.map((name) => <th key={name} scope="col">{name}</th>)}</tr></thead>
        <tbody>{branches.map((name) => <tr key={name}>
          <th scope="row">{name}</th>
          {scenarios.map((key) => {
            const row = details[name]?.scenario_evaluation?.results.find((item) => item.branch === name && item.scenario === key
              && item.seed === details[name]?.training_seed);
            return <td key={key}>{row ? <button type="button" className="btn btn-sm" disabled={recognizing} onClick={() => {
              setBranch(name); setScenario(key); setChannelFilter(''); setRecognition(null);
            }}>Accuracy {percent(row.accuracy)} · F1 {percent(row.macro_f1)}</button> : '—'}</td>;
          })}
        </tr>)}</tbody>
      </table></div>
      {selectedDetail && <button type="button" className="btn" disabled={busy}
        onClick={() => start(true)}>Đánh giá lại nhánh {branch} trên cả ba tập test</button>}
      {report && <p><a href={apiClient.getArtifactDownloadUrl(report.artifact_id)}>Tải kết quả nhánh {branch} (CSV)</a></p>}
      <CnnComparisonCharts details={details} branch={branch} scenario={scenario}
        channel={channelFilter} onBranchChange={setBranch}
        busy={busy || recognizing} onBenchmark={benchmark}
        onScenarioChange={(value) => { setScenario(value); setChannelFilter(''); }}
        onChannelChange={setChannelFilter} />
    </section>
    )}

    {area === 'compare' && (
    <section className="card">
      <h3>Nhận dạng một khung với checkpoint nhánh {branch}</h3>
      <fieldset className="experiment-controls" disabled={recognizing}>
        <div className="experiment-grid">
          <label className="form-group"><span className="form-label">Nhánh checkpoint</span>
            <select className="form-select" value={branch} onChange={(event) => {
              setBranch(event.target.value as Branch); setRecognition(null);
            }}>{branches.map((name) => <option key={name}>{name}</option>)}</select>
          </label>
          <label className="form-group"><span className="form-label">Kịch bản</span>
            <select className="form-select" value={scenario} onChange={(event) => {
              setScenario(event.target.value as Scenario); setChannelFilter(''); setRecognition(null);
            }}>{scenarios.map((name) => <option key={name}>{name}</option>)}</select>
          </label>
          <label className="form-group"><span className="form-label">Lượt huấn luyện nhánh {branch}</span>
            <select className="form-select" value={matching(branch).some((run) => run.run_id === selectedRuns[branch])
              ? selectedRuns[branch] : ''} onChange={(event) => {
                setSelectedRuns((previous) => ({ ...previous, [branch]: event.target.value }));
                setRecognition(null);
              }}>
              <option value="">{matching(branch).length ? 'Tự chọn kết quả tốt nhất' : 'Chưa có checkpoint'}</option>
              {matching(branch).map((run) => <option key={run.run_id} value={run.run_id}>{runLabel(run, branch)}</option>)}
            </select>
          </label>
          <label className="form-group"><span className="form-label">Nguồn khung</span>
            <select className="form-select" value={source} onChange={(event) => {
              setSource(event.target.value as typeof source); setRecognition(null);
            }}><option value="dataset">Khung trong dataset</option><option value="simulate">Mô phỏng khung mới</option></select>
          </label>
          {source === 'dataset' ? <label className="form-group"><span className="form-label">Mã khung</span>
            <input className="form-input" type="number" min={1} value={frameId}
              onChange={(event) => { setFrameId(Number(event.target.value)); setRecognition(null); }} />
          </label> : <>
            <label className="form-group"><span className="form-label">Điều chế phát</span>
              <select className="form-select" value={modulation} onChange={(event) => {
                setModulation(event.target.value); setRecognition(null);
              }}>{['QPSK', '16QAM', '64QAM'].map((name) => <option key={name}>{name}</option>)}</select>
            </label>
            <label className="form-group"><span className="form-label">Kênh truyền</span>
              <select className="form-select" value={effectiveSimChannel} onChange={(event) => {
                setSimChannel(event.target.value); setRecognition(null);
              }}>{(availableSimChannels.length ? availableSimChannels : ['rayleigh']).map((ch) => (
                <option key={ch} value={ch}>{formatChannel(ch)}</option>
              ))}</select>
            </label>
            <label className="form-group"><span className="form-label">SNR (dB)</span>
              <input className="form-input" type="number" value={snr}
                onChange={(event) => { setSnr(Number(event.target.value)); setRecognition(null); }} />
            </label>
          </>}
        </div>
        <button type="button" className="btn btn-primary" disabled={!selectedDetail || !selectedData}
          onClick={recognize}>{recognizing ? 'Đang nhận dạng…' : 'Nhận dạng khung'}</button>
        {selectedDetail && <button type="button" className="btn" onClick={() => onGoTo('flow')}>
          Xem các lớp CNN
        </button>}
      </fieldset>
      {!selectedData && <p>Chọn dataset cho {scenario} ở Khu vực 1.</p>}
      {selectedData && !selectedDetail && <p>Chọn hoặc huấn luyện checkpoint nhánh {branch} ở Khu vực 2.</p>}
      {recognition && (
        <div role="status" style={{ marginTop: 12, padding: '10px 12px', background: '#f8fafc', border: '1px solid #e2e8f0', borderRadius: 8 }}>
          <div>
            Dự đoán: <strong>{recognition.cnn_receiver.predicted_modulation}</strong>{' '}
            <span className={`status-badge ${recognition.cnn_receiver.is_correct ? 'status-pass' : 'status-fail'}`}>
              {recognition.cnn_receiver.is_correct ? 'Đúng nhãn' : 'Nhầm nhãn'}
            </span>
            {' · '}Độ tin cậy: <strong>{recognition.cnn_receiver.confidence_pct.toFixed(1)}%</strong>
            {' · '}Nhãn thật: <strong>{recognition.frame_info.true_modulation}</strong>
            {' · '}Kênh: {formatChannel(recognition.frame_info.channel_type)}
            {' · '}SNR: {recognition.frame_info.snr_db} dB
            {' · '}L = {recognition.frame_info.window_length}
          </div>
          <div className="experiment-grid" style={{ marginTop: 8 }}>
            <div>
              <strong>Bộ thu tham chiếu</strong>
              <p>Điều chế giả định {recognition.traditional_receiver.assumed_modulation}
                {' · '}BER {recognition.traditional_receiver.ber?.toExponential(3) ?? '—'}</p>
              <p className="card-subtitle">{recognition.traditional_receiver.note}</p>
            </div>
            <div>
              <strong>Bộ thu dùng CNN nhánh {branch}</strong>
              <p>Điều chế dự đoán {recognition.cnn_receiver.predicted_modulation}
                {' · '}BER {recognition.cnn_receiver.ber_after_cnn?.toExponential(3) ?? '—'}</p>
              <p className="card-subtitle">{recognition.cnn_receiver.bit_recovery_status}</p>
            </div>
          </div>
          <div style={{ marginTop: 6, fontSize: 13, color: '#475569' }}>
            Xác suất Softmax:{' '}
            {Object.entries(recognition.cnn_receiver.probabilities)
              .map(([cls, prob]) => `${cls}: ${(prob * 100).toFixed(1)}%`)
              .join(' · ')}
          </div>
        </div>
      )}
    </section>
    )}
    {active && area === 'flow' && <CnnFlowView datasets={datasets} runs={runs} experiment={{
      scenario, branch, dataset: selectedData, detail: selectedDetail,
      input: { source, frameId, modulation, channel: effectiveSimChannel, snr, seed: selectedData?.seed ?? 2026 },
      onScenarioChange: setScenario, onBranchChange: setBranch, onGoTo,
    }} />}
    {active && (area === 'train' || area === 'compare') && <div>
      {job && <div role="status" style={{ marginTop: 12 }}>
        <progress max={1} value={job.progress_ratio ?? 0} /> {job.current_step}
        {running(job) && <button type="button" className="btn" onClick={async () => {
          try { setJob((await apiClient.cancelJob(job.job_id)).job); }
          catch (err) { setError((err as Error).message); }
        }}>Hủy tác vụ</button>}
      </div>}
    </div>}
    {active && error && <p role="alert" className="banner banner-error">{error}</p>}
  </>;
}
