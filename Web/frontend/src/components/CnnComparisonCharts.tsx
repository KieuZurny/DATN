import { useState } from 'react';
import type { CNNRunDetail, CNNScenarioResult } from '../types/api';
import { PlotView } from './PlotView';
import { CnnPerformanceCharts } from './CnnPerformanceCharts';
import { bestRateCurve, confusionFor, downloadReportCsv, matrixMetrics, snrRegions, type SNRRegion } from '../utils/cnnComparison';

const branches = ['A', 'B', 'C'] as const;
const scenarios = ['TH1', 'TH2', 'TH5'] as const;
const colors = ['#2563eb', '#ea580c', '#7c3aed'];
type Branch = typeof branches[number];
type Scenario = typeof scenarios[number];
type Props = {
  details: Partial<Record<Branch, CNNRunDetail>>;
  branch: Branch; scenario: Scenario; channel: string;
  onBranchChange: (value: Branch) => void;
  onScenarioChange: (value: Scenario) => void;
  onChannelChange: (value: string) => void;
  busy: boolean;
  onBenchmark: () => void;
};

export function CnnComparisonCharts({
  details, branch, scenario, channel, onBranchChange, onScenarioChange, onChannelChange, busy, onBenchmark,
}: Props) {
  const [tab, setTab] = useState<'comparison' | 'branch' | 'performance'>('comparison');
  const [metric, setMetric] = useState<'accuracy' | 'macro_f1'>('accuracy');
  const [region, setRegion] = useState<SNRRegion>('all');
  const getRow = (name: Branch, key: Scenario) => details[name]?.scenario_evaluation?.results.find(
    (row) => row.branch === name && row.scenario === key && row.seed === details[name]?.training_seed,
  );
  const selected = branches.map((name) => getRow(name, scenario));
  const classes = selected.find(Boolean)?.class_names || ['QPSK', '16QAM', '64QAM'];
  const channels = [...new Set(selected.flatMap((row) =>
    Object.keys(row?.per_snr_channel || {})))].sort();
  const scenarioName=(key:Scenario)=>details[branch]?.storage==='ram'?({TH1:'G1 · Ngắn không ISI',TH2:'G2 · Dài không ISI',TH5:'G3 · Đa đường có ISI'})[key]:key;
  const baseScope = `${scenarioName(scenario)} · ${channel || 'Tất cả kênh'}`;
  const scope = `${baseScope} · ${snrRegions[region]}`;
  const chartName = (name: string) => `cnn_${name}_${scenario}_${channel || 'all'}_${region}`;
  const curves = (names: readonly string[], rows: (CNNScenarioResult | undefined)[]) => names.map((name, index) => {
    const row = rows[index];
    const groups = channel ? row?.per_snr_channel[channel] : row?.per_snr;
    const points = Object.entries(groups || {}).sort(([left], [right]) => Number(left) - Number(right));
    return {
      type: 'scatter', mode: 'lines+markers', name,
      x: points.map(([snr]) => Number(snr)),
      y: points.map(([, point]) => point.accuracy === null ? null : point.accuracy * 100),
      line: { color: colors[index] }, connectgaps: false,
    };
  });
  const snrLayout = {
    xaxis: { title: 'SNR (dB)' }, yaxis: { title: 'Accuracy (%)', range: [0, 100] },
    shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 100 / 3, y1: 100 / 3,
      line: { color: '#64748b', dash: 'dash' } }],
    annotations: [{ xref: 'paper', x: 1, y: 100 / 3, text: 'Mốc ngẫu nhiên 33,3%', showarrow: false, yshift: 12 }],
  };
  const channelStats = selected.map((row) => matrixMetrics(confusionFor(row, channel, region)));
  const branchCurves = curves(branches, selected);
  const scenarioCurves = curves(scenarios.map(scenarioName), scenarios.map((key) => getRow(branch, key)));
  const regionKeys = ['low', 'medium', 'high'] as const;
  const regionStats = regionKeys.map((key) => matrixMetrics(confusionFor(getRow(branch, scenario), channel, key)));
  const exportMetrics = () => downloadReportCsv(`${chartName('precision_recall_f1')}.csv`, [
    ['Nhánh', 'Kịch bản', 'Kênh', 'Vùng SNR', 'Lớp', 'Precision (%)', 'Recall (%)', 'F1 (%)', 'Số mẫu thật'],
    ...branches.flatMap((name, i) => classes.map((cls, j) => [name, scenario, channel || 'all', snrRegions[region], cls,
      ...(['precision', 'recall', 'f1'] as const).map((key) => channelStats[i] ? (channelStats[i]![key][j] * 100).toFixed(2) : 'N/A'),
      channelStats[i]?.support[j] ?? 'N/A'])),
  ]);
  const missing = branches.filter((_, index) => !channelStats[index]);
  const incompatible = selected.some((row) => row && JSON.stringify(row.class_names) !== JSON.stringify(classes));
  if (incompatible) return <p role="alert">Các checkpoint có thứ tự lớp khác nhau. Hãy chọn các lượt có cùng ánh xạ lớp.</p>;

  return <section aria-label="Đồ thị phân tích và so sánh CNN">
    <div className="sub-tabs" role="tablist" aria-label="Phân tích Test cố định">
      {([['comparison', 'So sánh 3 nhánh (A · B · C)'], ['branch', 'Phân tích sâu 1 nhánh'],
        ['performance', 'Độ trễ CPU & Đánh đổi']] as const).map(([value, label]) =>
        <button type="button" role="tab" aria-selected={tab === value}
          className={`sub-tab-btn ${tab === value ? 'active' : ''}`} key={value}
          onClick={() => setTab(value)}>{label}</button>)}
    </div>
    {tab === 'branch' && <div className="sub-tabs" role="group" aria-label="Nhánh đang xem">
      <strong>Nhánh đang xem:</strong>
      {branches.map((name, index) => <button type="button" key={name} aria-pressed={branch === name}
        className={`sub-tab-btn ${branch === name ? 'active' : ''}`} style={{ color: colors[index] }}
        onClick={() => onBranchChange(name)}>{name}</button>)}
    </div>}
    <div className="experiment-grid">
      <label className="form-group"><span className="form-label">Kịch bản so sánh</span>
        <select className="form-select" value={scenario} onChange={(event) => onScenarioChange(event.target.value as Scenario)}>
          {scenarios.map((name) => <option key={name} value={name}>{scenarioName(name)}</option>)}
        </select>
      </label>
      <label className="form-group"><span className="form-label">Kênh so sánh</span>
        <select className="form-select" value={channel} onChange={(event) => onChannelChange(event.target.value)}>
          <option value="">Tất cả kênh</option>
          {channels.map((name) => <option key={name} value={name}>{name === 'awgn' ? 'AWGN' : 'Rayleigh'}</option>)}
        </select>
      </label>
      {tab !== 'branch' && <label className="form-group"><span className="form-label">Vùng SNR phân tích</span>
        <select className="form-select" value={region} onChange={(event) => setRegion(event.target.value as SNRRegion)}>
          {Object.entries(snrRegions).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
        </select>
      </label>}
    </div>
    {tab === 'comparison' && <>
    <p className="card-subtitle">Bộ lọc vùng SNR áp dụng cho ma trận nhầm lẫn, chỉ số từng lớp, bản đồ 3 × 3 và tỷ lệ dự đoán.
      Đường Accuracy–SNR luôn hiển thị toàn dải. Đường nét đứt đen lấy giá trị cao nhất tại mỗi SNR trong các đường đang so sánh;
      đây là đường bao tham chiếu, không phải kết quả của một mô hình mới.</p>
    {missing.length > 0 && <p role="status">Chưa có đủ dữ liệu {scope} cho nhánh {missing.join(', ')}.
      Các ô thiếu được để trống. Có thể đánh giá lại lượt chạy để cập nhật dữ liệu theo kênh.</p>}

    <PlotView title={`Accuracy–SNR của A/B/C · ${baseScope}`} data={[...branchCurves, bestRateCurve(branchCurves)]}
      layout={snrLayout} exportFilename={chartName('branches_snr')} />

    <label className="form-group"><span className="form-label">Chỉ số trên bản đồ kết quả</span>
      <select className="form-select" value={metric} onChange={(event) => setMetric(event.target.value as typeof metric)}>
        <option value="accuracy">Accuracy</option><option value="macro_f1">Macro-F1</option>
      </select>
    </label>
    <PlotView title={`Bản đồ kết quả 3 × 3 · ${metric === 'accuracy' ? 'Accuracy' : 'Macro-F1'} · ${channel || 'Tất cả kênh'} · ${snrRegions[region]}`}
      data={[{ type: 'heatmap', x: scenarios.map(scenarioName), y: [...branches],
        z: branches.map((name) => scenarios.map((key) => {
            const value = matrixMetrics(confusionFor(getRow(name, key), channel, region));
          return value ? 100 * value[metric] : null;
        })), zmin: 0, zmax: 100, colorscale: 'Blues', hoverongaps: false,
        colorbar: { title: '%' }, texttemplate: '%{z:.1f}%',
        hovertemplate: 'Nhánh %{y} · %{x}<br>%{z:.2f}%<extra></extra>' }]}
      layout={{ xaxis: { title: 'Kịch bản' }, yaxis: { title: 'Nhánh', autorange: 'reversed' } }}
      exportFilename={`${chartName('matrix')}_${metric}`} />

    <h4>Ma trận nhầm lẫn chuẩn hóa · {scope}</h4>
    <div className="experiment-grid">
      {branches.map((name, index) => <div key={name}>
        {channelStats[index] ? <PlotView title={`Nhánh ${name} · ${channelStats[index]!.count} khung`} height={310}
          data={[{ type: 'heatmap', x: classes, y: classes, z: channelStats[index]!.normalized,
            zmin: 0, zmax: 100, colorscale: [[0, '#f8fafc'], [1, colors[index]]], hoverongaps: false,
            colorbar: { title: '%' }, texttemplate: '%{z:.1f}%',
            hovertemplate: 'Thật: %{y}<br>Dự đoán: %{x}<br>%{z:.1f}%<extra></extra>' }]}
          layout={{ xaxis: { title: 'Dự đoán' }, yaxis: { title: 'Nhãn thật', autorange: 'reversed' } }}
          exportFilename={`${chartName('confusion')}_${name}`} />
          : <p>Nhánh {name} · chưa có ma trận cho phạm vi đã chọn.</p>}
      </div>)}
    </div>

    <div className="experiment-grid">
      {(['precision', 'recall', 'f1'] as const).map((key) => <PlotView key={key}
        title={`${key === 'f1' ? 'F1-score' : key === 'precision' ? 'Precision' : 'Recall'} từng lớp · ${scope}`}
        data={branches.map((name, index) => ({ type: 'bar', name: `Nhánh ${name}`, x: classes,
          y: classes.map((_, j) => channelStats[index] ? 100 * channelStats[index]![key][j] : null), marker: { color: colors[index] } }))}
        layout={{ barmode: 'group', yaxis: { title: `${key === 'f1' ? 'F1' : key} (%)`, range: [0, 100] } }}
        exportFilename={chartName(`class_${key}`)} />)}
    </div>
    <div className="table-wrap"><table className="data-table" aria-label="Precision Recall F1 và số mẫu từng lớp">
      <thead><tr><th>Nhánh</th><th>Lớp</th><th>Precision</th><th>Recall</th><th>F1</th><th>Số mẫu thật</th></tr></thead>
      <tbody>{branches.flatMap((name, i) => classes.map((cls, j) => <tr key={`${name}-${cls}`}>
        <td>{name}</td><td>{cls}</td>{(['precision', 'recall', 'f1'] as const).map((key) =>
          <td key={key}>{channelStats[i] ? `${(channelStats[i]![key][j] * 100).toFixed(2)}%` : '—'}</td>)}
        <td>{channelStats[i]?.support[j] ?? '—'}</td></tr>))}</tbody>
    </table></div>
    <button type="button" className="btn" onClick={exportMetrics} disabled={channelStats.every((s) => !s)}>Tải Precision–Recall–F1 (CSV)</button>



    <PlotView title={`Tỷ lệ dự đoán từng lớp · ${scope}`}
      data={classes.map((name, classIndex) => ({ type: 'bar', name, x: [...branches],
        y: channelStats.map((value) => value ? value.predicted[classIndex] : null),
        marker: { color: colors[classIndex] } }))}
      layout={{ barmode: 'stack', yaxis: { title: 'Tỷ lệ dự đoán (%)', range: [0, 100] }, xaxis: { title: 'Nhánh' } }}
      exportFilename={chartName('prediction_distribution')} />

    </>}
    {tab === 'branch' && <>
    <PlotView title={`So sánh các nhóm cấu hình G1 / G2 / G3 theo SNR · Nhánh ${branch} · ${channel || 'Tất cả kênh'}`}
      data={[...scenarioCurves, bestRateCurve(scenarioCurves)]} layout={snrLayout}
      exportFilename={`${chartName('scenarios_snr')}_${branch}`} />
    <h4>Đối chiếu 3 vùng SNR (Thấp / Trung bình / Cao) · Nhánh {branch} · {baseScope}</h4>
    <div className="experiment-grid">
      <PlotView title="Accuracy và Macro-F1 theo vùng SNR" data={(['accuracy', 'macro_f1'] as const).map((key) => ({
        type: 'bar', name: key === 'accuracy' ? 'Accuracy' : 'Macro-F1', x: regionKeys.map((r) => snrRegions[r]),
        y: regionStats.map((s) => s ? 100 * s[key] : null), customdata: regionStats.map((s) => s?.count ?? 0),
        hovertemplate: '%{x}<br>%{y:.2f}%<br>N = %{customdata}<extra>%{fullData.name}</extra>',
      }))} layout={{ barmode: 'group', yaxis: { title: 'Tỷ lệ (%)', range: [0, 100] } }}
        exportFilename={`${chartName('snr_regions_metrics')}_${branch}`} />
      <PlotView title="Tỷ lệ dự đoán từng lớp theo vùng SNR" data={classes.map((name, j) => ({
        type: 'bar', name, x: regionKeys.map((r) => snrRegions[r]), y: regionStats.map((s) => s?.predicted[j] ?? null),
        marker: { color: colors[j] },
      }))} layout={{ barmode: 'stack', yaxis: { title: 'Tỷ lệ dự đoán (%)', range: [0, 100] } }}
        exportFilename={`${chartName('snr_regions_predictions')}_${branch}`} />
    </div>
    <p className="card-subtitle">Số mẫu: {regionKeys.map((key, i) => `${snrRegions[key]}: ${regionStats[i]?.count ?? 0}`).join(' · ')}.
      Vùng không có mẫu được để trống; nếu chưa có dữ liệu theo SNR, hãy đánh giá lại checkpoint.</p>
    </>}
    {tab === 'performance' && <CnnPerformanceCharts details={details} scenario={scenario} channel={channel} region={region}
      busy={busy} onBenchmark={onBenchmark} />}
  </section>;
}
