/**
 * Screen 6: Run History, Detail Inspector & 2–4 Run Comparator (`Web/frontend/src/pages/HistoryComparePage.tsx`).
 *
 * Implements Section 3 and Section 4 (Lịch sử và so sánh):
 * - Run list prioritizes: Thời gian, Loại thí nghiệm, Cấu hình rút gọn, Tiêu đề, Trạng thái.
 * - Right detail panel shows:
 *   1. Primary metrics as a clean label-value table.
 *   2. Effective configuration as a clean label-value table.
 *   3. Unified "Xuất kết quả" download menu.
 * - Logs, environment info, code fingerprint, full run/job IDs, and raw JSON are placed inside
 *   a collapsible "Thông tin kỹ thuật" section.
 * - 2-4 run comparison strictly separates OFDM physical metrics (BER, EVM, NMSE) from CNN classification metrics.
 */

import React, { useEffect, useState } from 'react';
import { apiClient } from '../api/client';
import { CollapsibleSection } from '../components/CollapsibleSection';
import { ExportMenu } from '../components/ExportMenu';
import type { RunComparisonResponse, RunRecord } from '../types/api';
import {
  METRIC_LABELS,
  buildConfigTableRows,
  formatChannel,
  formatConfigParamName,
  formatConfigValue,
  formatMetricValue,
  formatRunShortConfig,
  formatRunType,
  formatStatus,
  getStatusBadgeClass,
} from '../utils/labels';

interface HistoryComparePageProps {
  refreshTrigger: number;
}

const formatDateTime = (val?: string | null): string => {
  if (!val) return '—';
  try {
    const d = new Date(val);
    return isNaN(d.getTime()) ? String(val) : d.toLocaleString('vi-VN');
  } catch {
    return String(val);
  }
};

export const HistoryComparePage: React.FC<HistoryComparePageProps> = ({
  refreshTrigger,
}) => {
  const [runs, setRuns] = useState<RunRecord[]>([]);
  const [totalRuns, setTotalRuns] = useState<number>(0);

  // Filters
  const [filterType, setFilterType] = useState<string>('');
  const [filterStatus, setFilterStatus] = useState<string>('');
  const [filterChannel, setFilterChannel] = useState<string>('');
  const [searchQuery, setSearchQuery] = useState<string>('');

  // Detail & Compare Selection
  const [inspectedRun, setInspectedRun] = useState<RunRecord | null>(null);
  const [selectedRunIds, setSelectedRunIds] = useState<string[]>([]);
  const [comparisonData, setComparisonData] = useState<RunComparisonResponse | null>(
    null
  );
  const [compareError, setCompareError] = useState<string | null>(null);

  const fetchRuns = async () => {
    try {
      const res = await apiClient.listRuns({
        run_type: filterType || undefined,
        status: filterStatus || undefined,
        channel_type: filterChannel || undefined,
        search: searchQuery || undefined,
        limit: 100,
      });
      setRuns(res.items);
      setTotalRuns(res.total);
      if (!inspectedRun && res.items.length > 0) {
        const detail = await apiClient.getRun(res.items[0].run_id);
        setInspectedRun(detail);
      }
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    fetchRuns();
  }, [filterType, filterStatus, filterChannel, searchQuery, refreshTrigger]);

  const handleSelectRunForDetail = async (runId: string) => {
    try {
      const detail = await apiClient.getRun(runId);
      setInspectedRun(detail);
    } catch {
      // ignore
    }
  };

  const toggleCompareCheckbox = (runId: string) => {
    setCompareError(null);
    setSelectedRunIds((prev) => {
      if (prev.includes(runId)) {
        return prev.filter((id) => id !== runId);
      }
      if (prev.length >= 4) {
        setCompareError('Chỉ có thể chọn tối đa 4 lần chạy để so sánh cùng lúc.');
        return prev;
      }
      return [...prev, runId];
    });
  };

  const handleCompareSelected = async () => {
    if (selectedRunIds.length < 2 || selectedRunIds.length > 4) {
      setCompareError('Vui lòng chọn từ 2 đến 4 lần chạy trong bảng để so sánh.');
      return;
    }
    setCompareError(null);
    try {
      const res = await apiClient.compareRuns(selectedRunIds);
      setComparisonData(res);
    } catch (err: any) {
      setCompareError(err.message || 'Lỗi khi so sánh các lần chạy.');
    }
  };

  const inspectedMetricRows = Object.entries(inspectedRun?.metrics || {}).map(
    ([key, val]) => ({
      key,
      label: METRIC_LABELS[key] || formatConfigParamName(key),
      value: formatMetricValue(key, val),
    })
  );

  const inspectedConfigRows = buildConfigTableRows(inspectedRun?.config);

  const technicalPayloadString = inspectedRun
    ? JSON.stringify(
        {
          run_id: inspectedRun.run_id,
          job_id: inspectedRun.job_id,
          run_type: inspectedRun.run_type,
          status: inspectedRun.status,
          code_version: inspectedRun.code_version,
          created_at: inspectedRun.created_at,
          finished_at: inspectedRun.finished_at,
          config: inspectedRun.config,
          metrics: inspectedRun.metrics,
          environment: inspectedRun.environment,
        },
        null,
        2
      )
    : '';

  return (
    <div>
      {/* Filter & Compare Toolbar Card */}
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Lịch sử & Đối chiếu các lần chạy</h2>
            <p className="card-subtitle">
              Tra cứu kết quả các lần mô phỏng phát – thu, kiểm chứng thuật toán, tạo tập dữ liệu hoặc nhận dạng CNN và đối chiếu 2–4 lần chạy
            </p>
          </div>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
            <span style={{ fontSize: 13.5, color: '#475569' }}>
              Đã chọn so sánh: <strong>{selectedRunIds.length} / 4</strong>
            </span>
            <button
              type="button"
              className="btn btn-primary"
              disabled={selectedRunIds.length < 2 || selectedRunIds.length > 4}
              onClick={handleCompareSelected}
            >
              So sánh {selectedRunIds.length} lần chạy đã chọn
            </button>
            {comparisonData && (
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setComparisonData(null)}
              >
                Đóng bảng so sánh
              </button>
            )}
          </div>
        </div>

        {/* Filter Controls */}
        <div className="grid-4">
          <div className="form-group" style={{ marginBottom: 0 }}>
            <label className="form-label">Loại thí nghiệm</label>
            <select
              className="form-select"
              value={filterType}
              onChange={(e) => setFilterType(e.target.value)}
            >
              <option value="">Tất cả loại thí nghiệm</option>
              <option value="single_frame">Mô phỏng một khung</option>
              <option value="snr_sweep">Quét SNR</option>
              <option value="test_suite">Kiểm thử tự động</option>
              <option value="dataset_generate">Tạo dữ liệu</option>
              <option value="cnn_train">Huấn luyện nhận dạng CNN</option>
              <option value="cnn_evaluate">Đánh giá nhận dạng CNN</option>
              <option value="cnn_benchmark">Đo độ trễ CNN</option>
            </select>
          </div>

          <div className="form-group" style={{ marginBottom: 0 }}>
            <label className="form-label">Trạng thái</label>
            <select
              className="form-select"
              value={filterStatus}
              onChange={(e) => setFilterStatus(e.target.value)}
            >
              <option value="">Tất cả trạng thái</option>
              <option value="succeeded">Hoàn thành</option>
              <option value="failed">Không đạt</option>
              <option value="cancelled">Đã hủy</option>
              <option value="interrupted">Bị gián đoạn</option>
            </select>
          </div>

          <div className="form-group" style={{ marginBottom: 0 }}>
            <label className="form-label">Kênh truyền</label>
            <select
              className="form-select"
              value={filterChannel}
              onChange={(e) => setFilterChannel(e.target.value)}
            >
              <option value="">Tất cả kênh truyền</option>
              <option value="awgn">AWGN</option>
              <option value="rayleigh">Rayleigh đa đường</option>
            </select>
          </div>

          <div className="form-group" style={{ marginBottom: 0 }}>
            <label className="form-label">Tìm kiếm theo tiêu đề</label>
            <input
              type="text"
              className="form-input"
              placeholder="Nhập từ khóa tìm kiếm..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
            />
          </div>
        </div>
      </div>

      {compareError && (
        <div className="banner banner-error" style={{ marginTop: 14 }}>
          <span>{compareError}</span>
        </div>
      )}

      {/* Side-by-Side Comparison View (when active) */}
      {comparisonData && (
        <div className="card" style={{ marginTop: 16, border: '2px solid #1d4ed8' }}>
          <div className="card-header">
            <div>
              <h3 className="card-title">
                Bảng đối chiếu {comparisonData.runs.length} lần chạy đã chọn
              </h3>
              <p className="card-subtitle">
                Làm nổi bật các tham số cấu hình khác biệt và tách riêng chỉ số vật lý OFDM với chỉ số nhận dạng CNN
              </p>
            </div>
          </div>

          {/* Compatibility Warnings */}
          {comparisonData.warnings.length > 0 && (
            <div className="banner banner-warn" style={{ display: 'block' }}>
              <div style={{ fontWeight: 700, marginBottom: 4 }}>
                Lưu ý khi đối chiếu các lần chạy:
              </div>
              <ul style={{ margin: 0, paddingLeft: 18 }}>
                {comparisonData.warnings.map((w, idx) => (
                  <li key={idx}>{w}</li>
                ))}
              </ul>
            </div>
          )}

          {/* 1. Configuration Diff Table */}
          <h4 style={{ margin: '10px 0 8px', fontSize: 15 }}>
            1. Đối chiếu tham số cấu hình (các hàng tô vàng là tham số có sự khác biệt)
          </h4>
          <div className="table-wrap" style={{ marginBottom: 16 }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Tham số</th>
                  {comparisonData.runs.map((r, idx) => (
                    <th key={r.run_id}>
                      Lần chạy #{idx + 1}: {r.title}
                    </th>
                  ))}
                  <th>So sánh</th>
                </tr>
              </thead>
              <tbody>
                {comparisonData.config_diff.map((row) => (
                  <tr
                    key={row.parameter}
                    style={{
                      background: row.is_different ? '#fffbeb' : undefined,
                    }}
                  >
                    <td style={{ fontWeight: 600 }}>
                      {formatConfigParamName(row.parameter)}
                    </td>
                    {comparisonData.run_ids.map((rid) => (
                      <td key={rid} className="mono">
                        {formatConfigValue(
                          row.parameter,
                          row.values_by_run ? row.values_by_run[rid] : undefined
                        )}
                      </td>
                    ))}
                    <td>
                      {row.is_different ? (
                        <span className="status-badge status-warn">Khác nhau</span>
                      ) : (
                        <span style={{ color: '#64748b' }}>Giống nhau</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* 2. Separated OFDM Physical Metrics Table vs CNN Metrics Table */}
          <div className="grid-2">
            <div>
              <h4 style={{ margin: '0 0 8px', fontSize: 15 }}>
                2A. Chỉ số vật lý OFDM (BER / EVM / NMSE)
              </h4>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Tiêu đề lần chạy</th>
                      <th>Loại thí nghiệm</th>
                      <th>Kênh truyền</th>
                      <th>BER Nhánh C</th>
                      <th>NMSE kênh (LS)</th>
                      <th>EVM Nhánh C</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(comparisonData.ofdm_physical_metrics || []).map((m) => (
                      <tr key={m.run_id}>
                        <td style={{ fontWeight: 600 }}>{m.title || m.run_id}</td>
                        <td>{formatRunType(m.run_type)}</td>
                        <td>{formatChannel(m.channel_type)}</td>
                        <td className="mono">
                          {m.ber_c !== undefined && m.ber_c !== null
                            ? Number(m.ber_c).toFixed(5)
                            : '—'}
                        </td>
                        <td className="mono">
                          {m.channel_nmse !== undefined && m.channel_nmse !== null
                            ? Number(m.channel_nmse).toExponential(3)
                            : '—'}
                        </td>
                        <td className="mono">
                          {m.evm_c !== undefined && m.evm_c !== null
                            ? Number(m.evm_c).toFixed(4)
                            : '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div>
              <h4 style={{ margin: '0 0 8px', fontSize: 15 }}>
                2B. Chỉ số nhận dạng điều chế CNN (Tách biệt với chỉ số vật lý OFDM)
              </h4>
              {(comparisonData.cnn_classification_metrics || []).length === 0 ? (
                <div
                  style={{
                    padding: 16,
                    background: '#f8fafc',
                    border: '1px solid #e2e8f0',
                    borderRadius: 8,
                    color: '#475569',
                    fontSize: 13.5,
                  }}
                >
                  Các lần chạy đang chọn đều là thí nghiệm vật lý OFDM (chưa có lần chạy huấn luyện hoặc đánh giá CNN).
                </div>
              ) : (
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Tiêu đề lần chạy</th>
                        <th>Nhánh A (Acc / F1)</th>
                        <th>Nhánh B (Acc / F1)</th>
                        <th>Nhánh C (Acc / F1)</th>
                        <th>Tốt nhất</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(comparisonData.cnn_classification_metrics || []).map((cm) => {
                        const fmtPair = (acc: any, f1: any) => {
                          if (acc === null || acc === undefined) return '—';
                          const accStr = `${(Number(acc) * 100).toFixed(1)}%`;
                          const f1Str = f1 !== null && f1 !== undefined ? ` / ${Number(f1).toFixed(3)}` : '';
                          return `${accStr}${f1Str}`;
                        };
                        return (
                          <tr key={cm.run_id}>
                            <td style={{ fontWeight: 600 }}>{cm.title || cm.run_id}</td>
                            <td className="mono">{fmtPair(cm.acc_A, cm.f1_A)}</td>
                            <td className="mono">{fmtPair(cm.acc_B, cm.f1_B)}</td>
                            <td className="mono">{fmtPair(cm.acc_C, cm.f1_C)}</td>
                            <td className="mono" style={{ fontWeight: 700 }}>
                              {fmtPair(cm.accuracy, cm.macro_f1)}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Runs List + Selected Run Detail Inspector */}
      <div className="grid-2" style={{ marginTop: 16, gridTemplateColumns: '1.15fr 0.85fr' }}>
        <div className="card" style={{ marginTop: 0 }}>
          <div className="card-header">
            <h3 className="card-title">Danh sách các lần chạy ({totalRuns})</h3>
          </div>
          <div className="table-wrap" style={{ maxHeight: 620, overflowY: 'auto' }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Chọn</th>
                  <th>Thời gian</th>
                  <th>Loại thí nghiệm</th>
                  <th>Cấu hình rút gọn</th>
                  <th>Tiêu đề</th>
                  <th>Trạng thái</th>
                </tr>
              </thead>
              <tbody>
                {runs.map((r) => {
                  const isChecked = selectedRunIds.includes(r.run_id);
                  const isInspected = inspectedRun?.run_id === r.run_id;
                  return (
                    <tr
                      key={r.run_id}
                      style={{
                        background: isInspected ? '#eff6ff' : undefined,
                        cursor: 'pointer',
                      }}
                      onClick={() => handleSelectRunForDetail(r.run_id)}
                    >
                      <td onClick={(e) => e.stopPropagation()}>
                        <input
                          type="checkbox"
                          checked={isChecked}
                          onChange={() => toggleCompareCheckbox(r.run_id)}
                        />
                      </td>
                      <td className="mono" style={{ fontSize: 12.5, whiteSpace: 'nowrap' }}>
                        {formatDateTime(r.created_at)}
                      </td>
                      <td>{formatRunType(r.run_type)}</td>
                      <td style={{ fontSize: 13, color: '#475569' }}>
                        {formatRunShortConfig(r)}
                      </td>
                      <td style={{ fontWeight: 600 }}>{r.title}</td>
                      <td>
                        <span className={`status-badge ${getStatusBadgeClass(r.status)}`}>
                          {formatStatus(r.status)}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* Right: Run Detail Inspector */}
        <div className="card" style={{ marginTop: 0 }}>
          <div className="card-header">
            <div>
              <h3 className="card-title">Chi tiết lần chạy</h3>
              <p className="card-subtitle">
                Chỉ số chính, cấu hình thực nghiệm và tệp kết quả xuất bản
              </p>
            </div>
            {inspectedRun && (
              <ExportMenu
                artifacts={inspectedRun.artifacts || []}
                label="Xuất kết quả"
              />
            )}
          </div>

          {!inspectedRun ? (
            <div style={{ color: '#64748b', padding: 16 }}>
              Chọn một lần chạy trong bảng bên trái để xem chỉ số, cấu hình và tải tệp kết quả.
            </div>
          ) : (
            <div>
              <div
                style={{
                  marginBottom: 14,
                  paddingBottom: 10,
                  borderBottom: '1px solid #e2e8f0',
                }}
              >
                <div style={{ fontWeight: 700, fontSize: 15.5, color: '#0f172a' }}>
                  {inspectedRun.title}
                </div>
                <div
                  style={{
                    fontSize: 13.5,
                    color: '#475569',
                    marginTop: 6,
                    display: 'flex',
                    gap: 10,
                    alignItems: 'center',
                    flexWrap: 'wrap',
                  }}
                >
                  <span>
                    Loại: <strong>{formatRunType(inspectedRun.run_type)}</strong>
                  </span>
                  <span>•</span>
                  <span
                    className={`status-badge ${getStatusBadgeClass(
                      inspectedRun.status
                    )}`}
                  >
                    {formatStatus(inspectedRun.status)}
                  </span>
                  <span>•</span>
                  <span>
                    Thời gian: {formatDateTime(inspectedRun.created_at)}
                  </span>
                </div>
              </div>

              {/* 1. Primary Metrics Label-Value Table */}
              <div style={{ marginBottom: 16 }}>
                <div style={{ fontWeight: 700, fontSize: 14, marginBottom: 6 }}>
                  Chỉ số chính
                </div>
                {inspectedMetricRows.length === 0 ? (
                  <div style={{ fontSize: 13.5, color: '#64748b' }}>
                    Không có chỉ số tóm tắt cho lần chạy này.
                  </div>
                ) : (
                  <div className="table-wrap">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Chỉ số</th>
                          <th>Giá trị</th>
                        </tr>
                      </thead>
                      <tbody>
                        {inspectedMetricRows.map((row) => (
                          <tr key={row.key}>
                            <td style={{ fontWeight: 600 }}>{row.label}</td>
                            <td className="mono">{row.value}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              {/* 2. Effective Configuration Label-Value Table */}
              <div style={{ marginBottom: 16 }}>
                <div style={{ fontWeight: 700, fontSize: 14, marginBottom: 6 }}>
                  Cấu hình chính
                </div>
                {inspectedConfigRows.length === 0 ? (
                  <div style={{ fontSize: 13.5, color: '#64748b' }}>
                    Không có thông tin cấu hình.
                  </div>
                ) : (
                  <div className="table-wrap" style={{ maxHeight: 240, overflowY: 'auto' }}>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Tham số</th>
                          <th>Giá trị</th>
                        </tr>
                      </thead>
                      <tbody>
                        {inspectedConfigRows.map((row) => (
                          <tr key={row.label}>
                            <td>{row.label}</td>
                            <td className="mono">{row.value}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              {/* 3. Level 3: Technical Details (Collapsed by default) */}
              <CollapsibleSection
                title="Thông tin kỹ thuật"
                subtitle="Mã định danh, dấu vân tay mã nguồn, môi trường, nhật ký thực thi và JSON đầy đủ"
                variant="technical"
                copyText={technicalPayloadString}
                downloadName={`run_${inspectedRun.run_id}_technical.json`}
              >
                <div style={{ fontSize: 13, display: 'grid', gap: 4, marginBottom: 10 }}>
                  <div>
                    <strong>Mã lần chạy:</strong>{' '}
                    <code className="mono">{inspectedRun.run_id}</code>
                    {inspectedRun.job_id && (
                      <>
                        {' '}
                        • <strong>Mã tiến trình:</strong>{' '}
                        <code className="mono">{inspectedRun.job_id}</code>
                      </>
                    )}
                  </div>
                  <div>
                    <strong>Dấu vân tay mã nguồn:</strong>{' '}
                    <code className="mono">
                      {inspectedRun.code_version ||
                        inspectedRun.environment?.git_commit ||
                        '—'}
                    </code>
                  </div>
                </div>

                {inspectedRun.logs_text && (
                  <div style={{ marginBottom: 10 }}>
                    <div style={{ fontWeight: 600, fontSize: 12.5, marginBottom: 4 }}>
                      Nhật ký thực thi:
                    </div>
                    <pre
                      className="mono"
                      style={{
                        background: '#0f172a',
                        color: '#e2e8f0',
                        borderRadius: 6,
                        padding: 10,
                        fontSize: 12,
                        maxHeight: 160,
                        overflowY: 'auto',
                        margin: 0,
                      }}
                    >
                      {inspectedRun.logs_text}
                    </pre>
                  </div>
                )}

                <div>
                  <div style={{ fontWeight: 600, fontSize: 12.5, marginBottom: 4 }}>
                    Bản ghi JSON đầy đủ:
                  </div>
                  <pre
                    className="mono"
                    style={{
                      background: '#ffffff',
                      border: '1px solid #cbd5e1',
                      borderRadius: 6,
                      padding: 10,
                      fontSize: 12,
                      maxHeight: 200,
                      overflowY: 'auto',
                      margin: 0,
                    }}
                  >
                    {technicalPayloadString}
                  </pre>
                </div>
              </CollapsibleSection>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
