import type { CNNRunDetail } from '../types/api';
import { confusionFor, downloadReportCsv, matrixMetrics, snrRegions, type SNRRegion } from '../utils/cnnComparison';
import { PlotView } from './PlotView';

const branches = ['A', 'B', 'C'] as const;
const colors = ['#2563eb', '#ea580c', '#7c3aed'];

export function CnnPerformanceCharts({ details, scenario, channel, region, busy, onBenchmark }: {
  details: Partial<Record<'A' | 'B' | 'C', CNNRunDetail>>;
  scenario: 'TH1' | 'TH2' | 'TH5'; channel: string; region: SNRRegion;
  busy: boolean; onBenchmark: () => void;
}) {
  const measurements = branches.map((branch) => details[branch]?.scenario_latency?.results.find((r) =>
    r.branch === branch && r.scenario === scenario && r.seed === details[branch]?.training_seed));
  const protocols = branches.map((b, i) => measurements[i] ? details[b]?.scenario_latency?.protocol : undefined);
  const sessions = new Set(protocols.filter(Boolean).map((p) => p!.benchmark_id));
  const compatible = sessions.size === 1;
  const measured = measurements.some(Boolean);
  const missing = branches.filter((_, i) => !measurements[i]);
  const accuracies = branches.map((b) => {
    const row = details[b]?.scenario_evaluation?.results.find((r) => r.branch === b && r.scenario === scenario && r.seed === details[b]?.training_seed);
    return matrixMetrics(confusionFor(row, channel, region))?.accuracy;
  });
  const protocol = protocols.find(Boolean);
  const scope = `${scenario} · ${channel || 'Tất cả kênh'} · ${snrRegions[region]}`;

  function exportCsv() {
    downloadReportCsv(`cnn_do_tre_${scenario}.csv`, [
      ['Nhánh', 'Kịch bản', 'Kênh của tập test', 'Vùng SNR của tập test', 'Accuracy test (%)', 'Thiết bị', 'Số lần đo',
        'CNN trung bình (ms)', 'DSP+CNN trung bình (ms)', 'DSP+CNN P50 (ms)', 'DSP+CNN P95 (ms)', 'Tham chiếu biết điều chế (ms)'],
      ...branches.flatMap((branch, i) => {
        const row = measurements[i];
        return row ? [[branch, scenario, channel || 'all', snrRegions[region],
          accuracies[i] === undefined ? 'N/A' : (accuracies[i]! * 100).toFixed(2), 'CPU', row.latency.num_runs,
          row.latency.cnn_forward.mean_ms, row.latency.branch_pipeline.mean_ms,
          row.latency.branch_pipeline.p50_ms, row.latency.branch_pipeline.p95_ms, row.traditional.mean_ms]] : [];
      }),
    ]);
  }

  return <section aria-label="Đánh đổi độ chính xác và độ trễ">
    <h4>Độ chính xác và độ trễ · {scope}</h4>
    <button type="button" className="btn" disabled={busy || !branches.some((b) => details[b]?.branch_details[b]?.has_checkpoint)}
      onClick={onBenchmark}>Đo độ trễ các checkpoint đang chọn</button>
    {!measured && <p>Chưa có số đo độ trễ. Bấm nút trên để đo các nhánh đã chọn trên CPU; không cần huấn luyện lại.</p>}
    {measured && !compatible && <p role="status">Các checkpoint có số đo từ những lượt benchmark khác nhau.
      Bấm đo lại cùng lúc để lập biểu đồ so sánh.</p>}
    {measured && compatible && <>
      <p className="card-subtitle">CPU · Batch = 1 · {protocol?.num_runs} lần đo sau {protocol?.warmup} lần làm nóng
        · {protocol?.torch_threads} luồng PyTorch. Khung đo độ trễ dùng điều chế đầu tiên trong cấu hình, SNR = 10 dB;
        Accuracy lấy từ các mẫu test thuộc phạm vi đã chọn. {missing.length ? `Chưa có số đo nhánh ${missing.join(', ')}.` : 'Đã có số đo A/B/C.'}</p>
      <div className="experiment-grid">
        <PlotView title={`Thời gian xử lý trung bình · ${scenario}`} data={[
          { type: 'bar', name: 'CNN forward', x: [...branches], y: measurements.map((r) => r?.latency.cnn_forward.mean_ms ?? null),
            error_y: { type: 'data', symmetric: false, array: measurements.map((r) => r?.latency.cnn_forward.std_ms ?? 0),
              arrayminus: measurements.map((r) => r ? Math.min(r.latency.cnn_forward.std_ms, r.latency.cnn_forward.mean_ms) : 0), visible: true } },
          { type: 'bar', name: 'DSP + CNN phân loại', x: [...branches], y: measurements.map((r) => r?.latency.branch_pipeline.mean_ms ?? null),
            error_y: { type: 'data', symmetric: false, array: measurements.map((r) => r?.latency.branch_pipeline.std_ms ?? 0),
              arrayminus: measurements.map((r) => r ? Math.min(r.latency.branch_pipeline.std_ms, r.latency.branch_pipeline.mean_ms) : 0), visible: true } },
          { type: 'bar', name: 'Tham chiếu biết điều chế', x: [...branches], y: measurements.map((r) => r?.traditional.mean_ms ?? null) },
        ]} layout={{ barmode: 'group', yaxis: { title: 'Độ trễ (ms)', rangemode: 'tozero' }, xaxis: { title: 'Nhánh' }, margin: { t: 55 } }}
          exportFilename={`cnn_latency_${scenario}`} />
        <PlotView title={`Accuracy–độ trễ các nhánh · ${scope}`} data={branches.map((branch, i) => ({
          type: 'scatter', mode: 'markers+text', name: `Nhánh ${branch}`,
          x: measurements[i] && accuracies[i] !== undefined ? [measurements[i]!.latency.branch_pipeline.mean_ms] : [],
          y: measurements[i] && accuracies[i] !== undefined ? [accuracies[i]! * 100] : [],
          text: [`Nhánh ${branch}`], textposition: 'top center', marker: { size: 13, color: colors[i] },
          hovertemplate: '%{text}<br>DSP+CNN: %{x:.4f} ms<br>Accuracy: %{y:.2f}%<extra></extra>',
        }))} layout={{ xaxis: { title: 'Độ trễ DSP + CNN phân loại (ms)', rangemode: 'tozero' },
          yaxis: { title: 'Accuracy test (%)', range: [0, 100] } }} exportFilename={`cnn_accuracy_latency_${scenario}_${channel || 'all'}_${region}`} />
      </div>
      <div className="table-wrap"><table className="data-table" aria-label="Benchmark độ trễ CPU">
        <thead><tr><th>Nhánh</th><th>Accuracy test</th><th>CNN (ms)</th><th>DSP+CNN (ms)</th><th>P50 (ms)</th><th>P95 (ms)</th><th>Tham chiếu (ms)</th></tr></thead>
        <tbody>{branches.map((branch, i) => <tr key={branch}><th>{branch}</th>
          <td>{accuracies[i] === undefined ? '—' : `${(accuracies[i]! * 100).toFixed(2)}%`}</td>
          {[measurements[i]?.latency.cnn_forward.mean_ms, measurements[i]?.latency.branch_pipeline.mean_ms,
            measurements[i]?.latency.branch_pipeline.p50_ms, measurements[i]?.latency.branch_pipeline.p95_ms,
            measurements[i]?.traditional.mean_ms].map((value, j) => <td key={j}>{value === undefined ? '—' : value.toFixed(4)}</td>)}
        </tr>)}</tbody>
      </table></div>
      <p className="card-subtitle">Bộ thu tham chiếu thực hiện bỏ CP, FFT, LS/ZF và giải điều chế với nhãn đã biết.
        DSP+CNN được đo đến quyết định phân loại. Hai phạm vi xử lý được ghi riêng; mốc tham chiếu không có Accuracy
        nhận dạng mù nên không đặt lên đồ thị Accuracy–độ trễ. Thanh sai số là ±1 độ lệch chuẩn, giới hạn dưới tại 0 ms.</p>
      <button type="button" className="btn" onClick={exportCsv}>Tải bảng độ trễ (CSV)</button>
    </>}
  </section>;
}
