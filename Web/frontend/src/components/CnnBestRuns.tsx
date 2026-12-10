import type { CNNBestRun, CNNRunSummary } from '../types/api';

const scenarios = ['TH1', 'TH2', 'TH5'] as const;
const percent = (value: number) => `${(value * 100).toFixed(2)}%`;

export function CnnBestRuns({ records, runs, disabled, onSelect }: {
  records: CNNBestRun[];
  runs: CNNRunSummary[];
  disabled: boolean;
  onSelect: (record: CNNBestRun) => void;
}) {
  const ram = records.length > 0 && records.every(r=>r.storage==='ram');
  const label = (s:typeof scenarios[number]) => ram ? ({TH1:'G1 · Ngắn không ISI',TH2:'G2 · Dài không ISI',TH5:'G3 · Đa đường có ISI'})[s] : s;
  function exportTable() {
    const rows = [
      ['Nhánh', 'Dataset TH1', 'Dataset TH2', 'Dataset TH5', 'F1 validation TH1 (%)',
        'F1 validation TH2 (%)', 'F1 validation TH5 (%)', 'F1 validation thấp nhất (%)',
        'F1 validation trung bình (%)', 'Accuracy validation trung bình (%)', 'Epoch checkpoint'],
      ...records.map((r) => [r.branch, ...scenarios.map((s) => r.dataset_names[s]),
        ...scenarios.map((s) => (r.validation_by_scenario[s].macro_f1 * 100).toFixed(2)),
        ...[r.worst_macro_f1, r.mean_macro_f1, r.mean_accuracy].map((v) => (v * 100).toFixed(2)),
        String(r.best_epoch ?? '')]),
    ];
    const csv = rows.map((row) => row.map((cell) => `"${String(cell).replace(/"/g, '""')}"`).join(',')).join('\r\n');
    const url = URL.createObjectURL(new Blob(['\uFEFF', csv], { type: 'text/csv;charset=utf-8;' }));
    const link = document.createElement('a');
    link.href = url; link.download = 'Ket_qua_CNN_cao_nhat.csv'; link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  return <section className="card">
    <h3>Kết quả cao nhất qua các lần train</h3>
    <p>Giữ kết quả có Macro-F1 validation thấp nhất trong ba kịch bản cao nhất; nếu bằng nhau, xét F1 trung bình.
      Lần train sau có điểm thấp hơn sẽ giữ nguyên kết quả đã lưu.</p>
    <div className="table-wrap"><table className="data-table" aria-label="Kết quả CNN cao nhất qua các lần train">
      <caption style={{ textAlign: 'left', marginBottom: 8 }}>Bảng tổng hợp checkpoint tốt nhất của từng nhánh trên các bộ dữ liệu đã huấn luyện.</caption>
      <thead><tr><th scope="col">Nhánh</th>{scenarios.map((s) => <th key={s} scope="col">{label(s)} · F1 validation</th>)}
        <th scope="col">F1 thấp nhất</th><th scope="col">F1 trung bình</th><th scope="col">Accuracy trung bình</th>
        <th scope="col">Epoch</th><th scope="col">Thao tác</th></tr></thead>
      <tbody>{(['A', 'B', 'C'] as const).map((branch) => {
        const record = records.find((r) => r.branch === branch);
        return <tr key={branch}><th scope="row">{branch}{record&&<><br/><small>{record.training_mode==='dynamic'?'Sinh động':'Dataset tĩnh'}</small>{record.total_generated_frames?<><br/><small>{record.total_generated_frames.toLocaleString('vi-VN')} khung · {record.peak_vram_mb?.toFixed(0)} MB VRAM</small></>:null}</>}</th>{record ? <>
          {scenarios.map((s) => <td key={s}>{percent(record.validation_by_scenario[s].macro_f1)}
            <br /><small>{record.dataset_names[s]}</small></td>)}
          <td><strong>{percent(record.worst_macro_f1)}</strong></td><td>{percent(record.mean_macro_f1)}</td>
          <td>{percent(record.mean_accuracy)}</td><td>{record.best_epoch ?? '—'}</td>
          <td><button type="button" className="btn btn-sm" disabled={disabled || (record.storage!=='ram'&&scenarios.some((s) => !record.scenario_dataset_ids[s]))
            || !runs.some((run) => run.run_id === record.run_id)} onClick={() => onSelect(record)}>Dùng kết quả</button></td>
        </> : <td colSpan={8}>Chưa có kết quả huấn luyện hoàn tất.</td>}</tr>;
      })}</tbody>
    </table></div>
    <p className="card-subtitle">Các chỉ số đều thuộc tập validation tại checkpoint đã lưu. Dataset được ghi dưới từng điểm F1;
      các nhánh có thể đạt kỷ lục trên những bộ dữ liệu khác nhau.</p>
    <button type="button" className="btn" disabled={!records.length} onClick={exportTable}>Tải bảng CSV cho báo cáo</button>
  </section>;
}
