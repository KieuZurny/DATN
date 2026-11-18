/**
 * Screen 4: Dataset Generator, Validator & Single-Frame Viewer (`Web/frontend/src/pages/DatasetPage.tsx`).
 *
 * Implements Section 2, Section 3, and Section 4 (Dữ liệu):
 * - Main flow: Select parameters -> view estimated frames & size -> click "Tạo dữ liệu" -> view dataset list -> "Xem một khung".
 * - External dataset check prioritizes file upload (.npz + _meta.json); server file path check is in "Tùy chọn nâng cao".
 * - Dataset list shows name, frame count, modulations, channels, SNR levels, Train/Validation/Test counts, and download menu.
 * - Full IDs, SHA-256 fingerprint, and schema version live inside collapsible "Thông tin kỹ thuật".
 * - Frame viewer header is simply "Xem một khung" (no API route or internal variable names in the title).
 * - Branch A is plotted as a time-domain I[n], Q[n] waveform (never with a QAM constellation overlay),
 *   while Branches B and C are plotted as 1:1 I/Q constellations with `reference_in_normalized_coords`.
 */

import React, { useEffect, useState } from 'react';
import { apiClient } from '../api/client';
import { CollapsibleSection } from '../components/CollapsibleSection';
import { ExportMenu } from '../components/ExportMenu';
import { PlotView } from '../components/PlotView';
import type {
  DatasetEstimate,
  DatasetFrameView,
  DatasetRecord,
  OFDMConfigData,
  RunRecord,
} from '../types/api';
import {
  formatChannel,
  formatValidationCheckName,
} from '../utils/labels';

interface DatasetPageProps {
  activeConfig: OFDMConfigData;
  datasets: DatasetRecord[];
  onDatasetsChanged: () => Promise<void>;
  onRunCompleted: (run: RunRecord) => void;
}

const SPLIT_LABELS: Record<string, string> = {
  train: 'Train',
  val: 'Validation',
  test: 'Test',
};

export const DatasetPage: React.FC<DatasetPageProps> = ({
  activeConfig,
  datasets,
  onDatasetsChanged,
  onRunCompleted,
}) => {
  // Generator Form
  const [datasetName, setDatasetName] = useState<string>('ofdm_amr_dataset');
  const [snrMode, setSnrMode] = useState<'demo' | 'full' | 'custom'>('demo');
  const [customSnrStr, setCustomSnrStr] = useState<string>('0, 5, 10, 15, 20');
  const [framesPerCondition, setFramesPerCondition] = useState<number>(10);
  const [selectedChannels, setSelectedChannels] = useState<string[]>(['awgn', 'rayleigh']);

  // Live Estimate
  const [estimate, setEstimate] = useState<DatasetEstimate | null>(null);
  const [estimateError, setEstimateError] = useState<string | null>(null);

  // Upload / Path Validation
  const [uploadNpzFile, setUploadNpzFile] = useState<File | null>(null);
  const [uploadMetaFile, setUploadMetaFile] = useState<File | null>(null);
  const [npzPathInput, setNpzPathInput] = useState<string>('');

  // Selected Dataset & Frame Viewer
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>('');
  const [frameIdInput, setFrameIdInput] = useState<number>(0);
  const [frameView, setFrameView] = useState<DatasetFrameView | null>(null);

  // Status
  const [busy, setBusy] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const selectedDataset: DatasetRecord | null =
    datasets.find((d) => d.dataset_id === selectedDatasetId) || datasets[0] || null;

  useEffect(() => {
    if (!selectedDatasetId && datasets.length > 0) {
      setSelectedDatasetId(datasets[0].dataset_id);
    }
  }, [datasets, selectedDatasetId]);

  // Recompute dataset estimate whenever generator parameters change
  useEffect(() => {
    const customList =
      snrMode === 'custom'
        ? customSnrStr
            .split(',')
            .map((s) => Number(s.trim()))
            .filter((n) => !Number.isNaN(n))
        : null;

    apiClient
      .estimateDataset({
        config: activeConfig,
        num_frames_per_condition: Math.max(1, Number(framesPerCondition)),
        snr_mode: snrMode,
        custom_snr_list: customList,
        channel_types: selectedChannels,
      })
      .then((est) => {
        setEstimate(est);
        setEstimateError(null);
      })
      .catch((err) => {
        setEstimateError(err.message);
      });
  }, [activeConfig, snrMode, customSnrStr, framesPerCondition, selectedChannels]);

  // Load frame preview when selectedDataset or frameIdInput changes
  const handleInspectFrame = async (dsId?: string, fId?: number) => {
    const targetDs = dsId || selectedDataset?.dataset_id;
    const targetFrame = fId !== undefined ? fId : frameIdInput;
    if (!targetDs) return;
    setErrorMessage(null);
    try {
      const view = await apiClient.getDatasetFrame(targetDs, Number(targetFrame));
      setFrameView(view);
    } catch (err: any) {
      setErrorMessage(err.message || 'Không thể tải khung từ bộ dữ liệu.');
    }
  };

  useEffect(() => {
    if (selectedDataset) {
      const minFrame = selectedDataset.summary?.frame_id_min ?? 0;
      setFrameIdInput(minFrame);
      handleInspectFrame(selectedDataset.dataset_id, minFrame);
    }
  }, [selectedDataset?.dataset_id]);

  const handleGenerateDataset = async () => {
    if (selectedChannels.length === 0) {
      setErrorMessage('Vui lòng chọn ít nhất một kênh truyền.');
      return;
    }
    const customList =
      snrMode === 'custom'
        ? customSnrStr
            .split(',')
            .map((s) => Number(s.trim()))
            .filter((n) => !Number.isNaN(n))
        : null;

    setBusy('generate');
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      const { run } = await apiClient.createJob(
        'dataset_generate',
        {
          config: activeConfig,
          dataset_name: datasetName.trim() || 'ofdm_dataset',
          num_frames_per_condition: Number(framesPerCondition),
          snr_mode: snrMode,
          custom_snr_list: customList,
          channel_types: selectedChannels,
        },
        true
      );
      onRunCompleted(run);
      await onDatasetsChanged();
      if (run.dataset_id) {
        setSelectedDatasetId(run.dataset_id);
      }
      setStatusMessage(
        `Đã tạo bộ dữ liệu thành công (${run.metrics?.total_samples ?? ''} khung).`
      );
    } catch (err: any) {
      setErrorMessage(err.message || 'Lỗi khi tạo bộ dữ liệu.');
    } finally {
      setBusy(null);
    }
  };

  const handleUploadDataset = async () => {
    if (!uploadNpzFile) {
      setErrorMessage('Vui lòng chọn tệp .npz cần kiểm tra.');
      return;
    }
    setBusy('upload');
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      const ds = await apiClient.uploadDatasetFiles(uploadNpzFile, uploadMetaFile);
      await onDatasetsChanged();
      setSelectedDatasetId(ds.dataset_id);
      setStatusMessage(
        `Đã tải lên và kiểm tra thành công bộ dữ liệu "${ds.name}" (${ds.total_samples} khung).`
      );
    } catch (err: any) {
      setErrorMessage(err.message);
    } finally {
      setBusy(null);
    }
  };

  const handleValidateByPath = async () => {
    if (!npzPathInput.trim()) return;
    setBusy('validate_path');
    setErrorMessage(null);
    setStatusMessage(null);
    try {
      const ds = await apiClient.validateDatasetByPath(npzPathInput.trim());
      await onDatasetsChanged();
      setSelectedDatasetId(ds.dataset_id);
      setStatusMessage(
        `Bộ dữ liệu "${ds.name}" (${ds.total_samples} khung) hợp lệ và đã được thêm vào danh sách.`
      );
    } catch (err: any) {
      setErrorMessage(err.message);
    } finally {
      setBusy(null);
    }
  };

  const toggleChannel = (ch: string) => {
    setSelectedChannels((prev) =>
      prev.includes(ch) ? prev.filter((c) => c !== ch) : [...prev, ch]
    );
  };

  const formatSnrSummary = (snrs?: number[]): string => {
    if (!snrs || snrs.length === 0) return '—';
    if (snrs.length <= 4) return `${snrs.join(', ')} dB`;
    return `${snrs[0]} đến ${snrs[snrs.length - 1]} dB (${snrs.length} mức)`;
  };

  const branchALen = frameView?.branches.A.normalized?.length || 128;
  const branchASampleIndices = Array.from({ length: branchALen }, (_, i) => i);

  return (
    <div className="workbench-layout">
      {/* LEFT PANEL: Generator & External Validator */}
      <div className="control-panel">
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Tạo tập dữ liệu 3 nhánh A / B / C</h3>
              <p className="card-subtitle">
                Thiết lập điều kiện phát - kênh - thu, ước tính dung lượng và đóng gói tệp .npz
              </p>
            </div>
          </div>

          <div className="form-group">
            <label className="form-label">Tên tập dữ liệu</label>
            <input
              type="text"
              className="form-input"
              value={datasetName}
              onChange={(e) => setDatasetName(e.target.value)}
            />
          </div>

          <div className="form-group">
            <label className="form-label">Chế độ dải SNR</label>
            <select
              className="form-select"
              value={snrMode}
              onChange={(e) => setSnrMode(e.target.value as 'demo' | 'full' | 'custom')}
            >
              <option value="demo">Demo nhanh (0, 10, 20 dB — 3 mức)</option>
              <option value="full">Đầy đủ (-10 đến 20 dB, bước 2 dB — 16 mức)</option>
              <option value="custom">Tùy chỉnh danh sách SNR</option>
            </select>
          </div>

          {snrMode === 'custom' && (
            <div className="form-group">
              <label className="form-label">Danh sách SNR tùy chỉnh (dB)</label>
              <input
                type="text"
                className="form-input mono"
                value={customSnrStr}
                onChange={(e) => setCustomSnrStr(e.target.value)}
              />
            </div>
          )}

          <div className="form-group">
            <label className="form-label">Số khung mỗi điều kiện (điều chế × kênh × SNR)</label>
            <input
              type="number"
              min="1"
              max="5000"
              className="form-input mono"
              value={framesPerCondition}
              onChange={(e) => setFramesPerCondition(Number(e.target.value))}
            />
          </div>

          <div className="form-group">
            <label className="form-label">Kênh truyền đưa vào dữ liệu</label>
            <div style={{ display: 'flex', gap: 14, marginTop: 4, flexWrap: 'wrap' }}>
              {activeConfig.channel_types.map((ch) => (
                <label key={ch} style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <input
                    type="checkbox"
                    checked={selectedChannels.includes(ch)}
                    onChange={() => toggleChannel(ch)}
                  />
                  <span>{formatChannel(ch)}</span>
                </label>
              ))}
            </div>
          </div>

          {/* Pre-run Footprint Estimation Box */}
          {estimate && (
            <div
              style={{
                background: '#f8fafc',
                border: '1px solid #cbd5e1',
                borderRadius: 8,
                padding: 12,
                marginBottom: 12,
                fontSize: 13.5,
              }}
            >
              <div style={{ fontWeight: 700, color: '#0f172a', marginBottom: 6 }}>
                Ước tính trước khi tạo:
              </div>
              <div style={{ display: 'grid', gap: 5 }}>
                <div>
                  Số tổ hợp điều kiện:{' '}
                  <strong>
                    {estimate.modulations.length} điều chế × {estimate.effective_channel_types.length} kênh ×{' '}
                    {estimate.effective_snr_list.length} mức SNR = {estimate.total_conditions}
                  </strong>
                </div>
                <div>
                  Tổng số khung: <strong>{estimate.total_samples.toLocaleString('vi-VN')} khung</strong>
                </div>
                <div>
                  Train / Validation / Test:{' '}
                  <strong>
                    {estimate.split_counts.train} / {estimate.split_counts.val} / {estimate.split_counts.test}
                  </strong>
                </div>
                <div style={{ color: '#1d4ed8' }}>
                  Dung lượng ước tính (A/B/C):{' '}
                  <strong>
                    {estimate.min_abc_mb >= 1
                      ? `${estimate.min_abc_mb.toFixed(2)} MB`
                      : `${estimate.min_abc_kb.toFixed(1)} KB`}
                  </strong>
                </div>
              </div>
              {estimate.warnings && estimate.warnings.length > 0 && (
                <div
                  style={{
                    marginTop: 8,
                    padding: 8,
                    background: '#fffbeb',
                    border: '1px solid #fcd34d',
                    borderRadius: 6,
                    fontSize: 12.5,
                    color: '#92400e',
                  }}
                >
                  {estimate.warnings.map((w, i) => (
                    <div key={i}>{w}</div>
                  ))}
                </div>
              )}
            </div>
          )}

          {estimateError && (
            <div className="banner banner-error" style={{ marginBottom: 10 }}>
              <span>{estimateError}</span>
            </div>
          )}

          <button
            type="button"
            className="btn btn-primary"
            style={{ width: '100%' }}
            disabled={busy !== null || !estimate}
            onClick={handleGenerateDataset}
          >
            {busy === 'generate' ? 'Đang tạo dữ liệu...' : 'Tạo dữ liệu'}
          </button>
        </div>

        {/* External Dataset Validator Card */}
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Kiểm tra dữ liệu có sẵn</h3>
              <p className="card-subtitle">Tải tệp dữ liệu lên để kiểm tra cấu trúc và chất lượng</p>
            </div>
          </div>

          <div className="form-group">
            <label className="form-label">Tệp dữ liệu (.npz)</label>
            <input
              type="file"
              accept=".npz"
              className="form-input"
              onChange={(e) => setUploadNpzFile(e.target.files?.[0] || null)}
            />
          </div>
          <div className="form-group">
            <label className="form-label">Tệp thông tin đi kèm (_meta.json)</label>
            <input
              type="file"
              accept=".json"
              className="form-input"
              onChange={(e) => setUploadMetaFile(e.target.files?.[0] || null)}
            />
          </div>
          <button
            type="button"
            className="btn"
            style={{ width: '100%' }}
            disabled={busy !== null || !uploadNpzFile}
            onClick={handleUploadDataset}
          >
            {busy === 'upload' ? 'Đang tải lên và kiểm tra...' : 'Tải lên và kiểm tra'}
          </button>

          <CollapsibleSection
            title="Tùy chọn nâng cao: Kiểm tra theo đường dẫn máy chủ"
            variant="advanced"
          >
            <div className="form-group" style={{ marginBottom: 8 }}>
              <label className="form-label">Đường dẫn tệp .npz trên máy chủ</label>
              <input
                type="text"
                className="form-input mono"
                placeholder="VD: data/ofdm_dataset.npz"
                value={npzPathInput}
                onChange={(e) => setNpzPathInput(e.target.value)}
              />
            </div>
            <button
              type="button"
              className="btn btn-sm"
              disabled={busy !== null || !npzPathInput.trim()}
              onClick={handleValidateByPath}
            >
              {busy === 'validate_path' ? 'Đang kiểm tra...' : 'Kiểm tra đường dẫn'}
            </button>
          </CollapsibleSection>
        </div>
      </div>

      {/* MAIN AREA: Dataset List + Quality Summary + Single-Frame Viewer */}
      <div>
        {statusMessage && (
          <div className="banner banner-pass">
            <span>{statusMessage}</span>
          </div>
        )}
        {errorMessage && (
          <div className="banner banner-error">
            <span>{errorMessage}</span>
          </div>
        )}

        {/* Registered Datasets List */}
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Danh sách tập dữ liệu ({datasets.length})</h3>
            </div>
          </div>

          {datasets.length === 0 ? (
            <div style={{ padding: '20px 10px', color: '#64748b', textAlign: 'center' }}>
              Chưa có tập dữ liệu nào. Hãy bấm <strong>"Tạo tập dữ liệu"</strong> ở cột bên trái.
            </div>
          ) : (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Tên tập dữ liệu</th>
                    <th>Số khung</th>
                    <th>Điều chế</th>
                    <th>Kênh truyền</th>
                    <th>SNR</th>
                    <th>Train / Validation / Test</th>
                    <th>Trạng thái</th>
                    <th>Thao tác</th>
                  </tr>
                </thead>
                <tbody>
                  {datasets.map((ds) => {
                    const isSelected = selectedDataset?.dataset_id === ds.dataset_id;
                    const mods = Object.keys(ds.summary?.class_counts || {});
                    const chans = Object.keys(ds.summary?.channel_counts || {}).map(formatChannel);
                    const splits = ds.summary?.split_counts || { train: 0, val: 0, test: 0 };
                    return (
                      <tr
                        key={ds.dataset_id}
                        style={{
                          background: isSelected ? '#eff6ff' : undefined,
                          cursor: 'pointer',
                        }}
                        onClick={() => setSelectedDatasetId(ds.dataset_id)}
                      >
                        <td style={{ fontWeight: 700 }}>{ds.name}</td>
                        <td className="mono">{ds.total_samples.toLocaleString('vi-VN')}</td>
                        <td>{mods.join(', ') || 'QPSK, 16QAM, 64QAM'}</td>
                        <td>{chans.join(', ') || '—'}</td>
                        <td>{formatSnrSummary(ds.summary?.snr_values)}</td>
                        <td className="mono">
                          {splits.train} / {splits.val} / {splits.test}
                        </td>
                        <td>
                          <span
                            className={`status-badge ${
                              ds.validation?.valid ? 'status-pass' : 'status-fail'
                            }`}
                          >
                            {ds.validation?.valid ? 'Hợp lệ' : 'Không hợp lệ'}
                          </span>
                        </td>
                        <td onClick={(e) => e.stopPropagation()}>
                          <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
                            <button
                              type="button"
                              className="btn btn-sm"
                              onClick={() => {
                                setSelectedDatasetId(ds.dataset_id);
                                const minF = ds.summary?.frame_id_min ?? 0;
                                setFrameIdInput(minF);
                                handleInspectFrame(ds.dataset_id, minF);
                              }}
                            >
                              Xem một khung
                            </button>
                            <ExportMenu
                              artifacts={ds.artifacts || []}
                              label="Tải xuống"
                            />
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Single-Frame Viewer ("Xem một khung") */}
        {selectedDataset && (
          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">Xem một khung</h3>
                <p className="card-subtitle">
                  Tập dữ liệu đang chọn: <strong>{selectedDataset.name}</strong> (Chỉ số khung từ{' '}
                  {selectedDataset.summary.frame_id_min} đến {selectedDataset.summary.frame_id_max})
                </p>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <label className="form-label" style={{ marginBottom: 0 }}>
                  Chỉ số khung:
                </label>
                <input
                  type="number"
                  min={selectedDataset.summary.frame_id_min}
                  max={selectedDataset.summary.frame_id_max}
                  className="form-input mono"
                  style={{ width: 95 }}
                  value={frameIdInput}
                  onChange={(e) => setFrameIdInput(Number(e.target.value))}
                />
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  onClick={() =>
                    handleInspectFrame(selectedDataset.dataset_id, frameIdInput)
                  }
                >
                  Xem khung này
                </button>
              </div>
            </div>

            {frameView && (
              <div>
                <div className="grid-4" style={{ marginBottom: 14 }}>
                  <div className="kpi-box">
                    <div className="kpi-label">Loại điều chế</div>
                    <div className="kpi-value">{frameView.mod_type}</div>
                    <div className="kpi-sub">Nhãn lớp: {frameView.mod_label}</div>
                  </div>

                  <div className="kpi-box">
                    <div className="kpi-label">Kênh truyền & SNR</div>
                    <div className="kpi-value">
                      {formatChannel(frameView.channel_type)} @ {frameView.snr_nominal_db} dB
                    </div>
                    <div className="kpi-sub">
                      Tập dữ liệu: {SPLIT_LABELS[frameView.split_name] || frameView.split_name}
                    </div>
                  </div>

                  <div className="kpi-box">
                    <div className="kpi-label">BER Nhánh C</div>
                    <div className="kpi-value">
                      {frameView.frame_record?.ber_C !== undefined &&
                      frameView.frame_record?.ber_C !== null
                        ? Number(frameView.frame_record.ber_C).toFixed(5)
                        : '—'}
                    </div>
                    <div className="kpi-sub">Tỷ lệ lỗi bit của khung</div>
                  </div>

                  <div className="kpi-box">
                    <div className="kpi-label">Sai số ước lượng kênh (NMSE)</div>
                    <div className="kpi-value">
                      {frameView.frame_record?.channel_nmse !== undefined &&
                      frameView.frame_record?.channel_nmse !== null
                        ? Number(frameView.frame_record.channel_nmse).toExponential(3)
                        : '—'}
                    </div>
                    <div className="kpi-sub">Ước lượng kênh LS từ preamble</div>
                  </div>
                </div>

                {/* 3 Branch Plots: Branch A is Time-Domain Waveform, Branches B & C are 1:1 I/Q Constellations */}
                <div className="grid-3">
                  {/* Branch A: Time-domain samples after CP removal, before FFT */}
                  <div className="card branch-card-A" style={{ marginTop: 0 }}>
                    <PlotView
                      title="Nhánh A — Mẫu thời gian sau bỏ CP (Trước FFT)"
                      subtitle={`Miền thời gian I[n], Q[n] (${branchALen} mẫu) • Công suất = ${frameView.branches.A.power_after_norm.toFixed(4)}`}
                      height={310}
                      exportFilename={`dataset_frame_${frameView.frame_id}_branch_A_waveform`}
                      data={[
                        {
                          x: branchASampleIndices,
                          y: frameView.branches.A.normalized?.i || [],
                          type: 'scatter',
                          mode: 'lines',
                          name: 'I[n] (Thực)',
                          line: { color: '#1d4ed8', width: 1.5 },
                        },
                        {
                          x: branchASampleIndices,
                          y: frameView.branches.A.normalized?.q || [],
                          type: 'scatter',
                          mode: 'lines',
                          name: 'Q[n] (Ảo)',
                          line: { color: '#dc2626', width: 1.5, dash: 'dot' },
                        },
                      ]}
                      layout={{
                        xaxis: { title: 'Chỉ số mẫu thời gian n (0..127)' },
                        yaxis: { title: 'Biên độ chuẩn hóa' },
                      }}
                    />
                  </div>

                  {/* Branch B: Frequency-domain symbols after FFT, before equalization */}
                  <div className="card branch-card-B" style={{ marginTop: 0 }}>
                    <PlotView
                      title="Nhánh B — Ký hiệu tần số sau FFT (Trước cân bằng)"
                      subtitle={`Miền tần số • Công suất = ${frameView.branches.B.power_after_norm.toFixed(4)}`}
                      height={310}
                      equalAspect={true}
                      fixedRange={[-1.8, 1.8]}
                      exportFilename={`dataset_frame_${frameView.frame_id}_branch_B_constellation`}
                      data={[
                        ...(frameView.branches.B.reference_in_normalized_coords
                          ? [
                              {
                                x: frameView.branches.B.reference_in_normalized_coords.i,
                                y: frameView.branches.B.reference_in_normalized_coords.q,
                                type: 'scatter',
                                mode: 'markers',
                                name: 'Tham chiếu sau chuẩn hóa',
                                marker: { color: '#64748b', size: 7, symbol: 'cross-thin' },
                              },
                            ]
                          : []),
                        {
                          x: frameView.branches.B.normalized?.i || [],
                          y: frameView.branches.B.normalized?.q || [],
                          type: 'scatter',
                          mode: 'markers',
                          name: 'Nhánh B',
                          marker: { color: '#ea580c', size: 6 },
                        },
                      ]}
                      layout={{
                        xaxis: { title: 'I (Sau chuẩn hóa)' },
                        yaxis: { title: 'Q (Sau chuẩn hóa)' },
                      }}
                    />
                  </div>

                  {/* Branch C: Frequency-domain symbols after LS + ZF equalization */}
                  <div className="card branch-card-C" style={{ marginTop: 0 }}>
                    <PlotView
                      title="Nhánh C — Ký hiệu tần số sau LS + cân bằng ZF"
                      subtitle={`Miền tần số • Công suất = ${frameView.branches.C.power_after_norm.toFixed(4)}`}
                      height={310}
                      equalAspect={true}
                      fixedRange={[-1.8, 1.8]}
                      exportFilename={`dataset_frame_${frameView.frame_id}_branch_C_constellation`}
                      data={[
                        ...(frameView.branches.C.reference_in_normalized_coords
                          ? [
                              {
                                x: frameView.branches.C.reference_in_normalized_coords.i,
                                y: frameView.branches.C.reference_in_normalized_coords.q,
                                type: 'scatter',
                                mode: 'markers',
                                name: 'Tham chiếu sau chuẩn hóa',
                                marker: { color: '#64748b', size: 7, symbol: 'cross-thin' },
                              },
                            ]
                          : []),
                        {
                          x: frameView.branches.C.normalized?.i || [],
                          y: frameView.branches.C.normalized?.q || [],
                          type: 'scatter',
                          mode: 'markers',
                          name: 'Nhánh C',
                          marker: { color: '#7c3aed', size: 6 },
                        },
                      ]}
                      layout={{
                        xaxis: { title: 'I (Sau chuẩn hóa)' },
                        yaxis: { title: 'Q (Sau chuẩn hóa)' },
                      }}
                    />
                  </div>
                </div>

                {/* Level 3: Technical Details for Frame */}
                <CollapsibleSection
                  title="Thông tin kỹ thuật của khung"
                  variant="technical"
                  copyText={JSON.stringify(frameView.frame_record, null, 2)}
                >
                  <div style={{ fontSize: 13, display: 'grid', gap: 4, marginBottom: 8 }}>
                    <div>
                      <strong>Mã định danh khung:</strong>{' '}
                      <code className="mono">{frameView.web_frame_key}</code> •{' '}
                      <strong>Vị trí mẫu trong mảng:</strong>{' '}
                      <code className="mono">#{frameView.sample_index}</code>
                    </div>
                    <div>
                      <strong>RMS trước chuẩn hóa:</strong> Nhánh A ={' '}
                      <code className="mono">
                        {frameView.branches.A.rms_before_norm !== null &&
                        frameView.branches.A.rms_before_norm !== undefined
                          ? Number(frameView.branches.A.rms_before_norm).toFixed(5)
                          : '—'}
                      </code>{' '}
                      • Nhánh B ={' '}
                      <code className="mono">
                        {frameView.branches.B.rms_before_norm !== null &&
                        frameView.branches.B.rms_before_norm !== undefined
                          ? Number(frameView.branches.B.rms_before_norm).toFixed(5)
                          : '—'}
                      </code>{' '}
                      • Nhánh C ={' '}
                      <code className="mono">
                        {frameView.branches.C.rms_before_norm !== null &&
                        frameView.branches.C.rms_before_norm !== undefined
                          ? Number(frameView.branches.C.rms_before_norm).toFixed(5)
                          : '—'}
                      </code>
                    </div>
                  </div>
                </CollapsibleSection>
              </div>
            )}
          </div>
        )}

        {/* Selected Dataset Quality Report & Distributions */}
        {selectedDataset && (
          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">
                  Báo cáo chất lượng & Phân bố dữ liệu — {selectedDataset.name}
                </h3>
                <p className="card-subtitle">
                  Tổng số mẫu: {selectedDataset.total_samples.toLocaleString('vi-VN')} khung • Dung lượng đĩa:{' '}
                  {(selectedDataset.file_size_bytes / 1024).toFixed(1)} KB
                </p>
              </div>
              <ExportMenu
                artifacts={selectedDataset.artifacts || []}
                label="Xuất kết quả"
              />
            </div>

            <div className="grid-4" style={{ marginBottom: 14 }}>
              <div className="kpi-box">
                <div className="kpi-label">Phân bố theo điều chế</div>
                <div style={{ marginTop: 6, fontSize: 13.5, display: 'grid', gap: 3 }}>
                  {Object.entries(selectedDataset.summary.class_counts || {}).map(
                    ([mod, cnt]) => (
                      <div key={mod}>
                        {mod}: <strong>{cnt}</strong> khung
                      </div>
                    )
                  )}
                </div>
              </div>

              <div className="kpi-box">
                <div className="kpi-label">Phân bố theo kênh truyền</div>
                <div style={{ marginTop: 6, fontSize: 13.5, display: 'grid', gap: 3 }}>
                  {Object.entries(selectedDataset.summary.channel_counts || {}).map(
                    ([ch, cnt]) => (
                      <div key={ch}>
                        {formatChannel(ch)}: <strong>{cnt}</strong> khung
                      </div>
                    )
                  )}
                </div>
              </div>

              <div className="kpi-box">
                <div className="kpi-label">Phân bố Train / Validation / Test</div>
                <div style={{ marginTop: 6, fontSize: 13.5, display: 'grid', gap: 3 }}>
                  {Object.entries(selectedDataset.summary.split_counts || {}).map(
                    ([sp, cnt]) => (
                      <div key={sp}>
                        {SPLIT_LABELS[sp] || sp}: <strong>{cnt}</strong> khung
                      </div>
                    )
                  )}
                </div>
              </div>

              <div className="kpi-box">
                <div className="kpi-label">Chỉ số vật lý trung bình</div>
                <div style={{ marginTop: 6, fontSize: 13.5, display: 'grid', gap: 3 }}>
                  <div>
                    BER Nhánh C TB:{' '}
                    <strong className="mono">
                      {selectedDataset.summary.mean_ber_c !== null
                        ? selectedDataset.summary.mean_ber_c.toFixed(5)
                        : '—'}
                    </strong>
                  </div>
                  <div>
                    NMSE kênh TB:{' '}
                    <strong className="mono">
                      {selectedDataset.summary.mean_channel_nmse !== null
                        ? selectedDataset.summary.mean_channel_nmse.toExponential(3)
                        : '—'}
                    </strong>
                  </div>
                  <div>
                    Chỉ số khung:{' '}
                    <strong className="mono">
                      {selectedDataset.summary.frame_id_min}..{selectedDataset.summary.frame_id_max}
                    </strong>
                  </div>
                </div>
              </div>
            </div>

            {/* Validation Checks List & Split x Class Table */}
            <div className="grid-2">
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Hạng mục kiểm tra</th>
                      <th>Kết quả</th>
                      <th>Chi tiết</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(selectedDataset.validation?.checks || []).map((chk, idx) => (
                      <tr key={idx}>
                        <td style={{ fontWeight: 600 }}>
                          {formatValidationCheckName(chk.name)}
                        </td>
                        <td>
                          <span
                            className={`status-badge ${
                              chk.passed ? 'status-pass' : 'status-fail'
                            }`}
                          >
                            {chk.passed ? 'Đạt' : 'Không đạt'}
                          </span>
                        </td>
                        <td style={{ fontSize: 13 }}>{chk.detail}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Tập dữ liệu</th>
                      {Object.keys(selectedDataset.summary.class_counts || {}).map((m) => (
                        <th key={m}>{m}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(selectedDataset.summary.split_by_class || {}).map(
                      ([sp, byMod]) => (
                        <tr key={sp}>
                          <td style={{ fontWeight: 700 }}>{SPLIT_LABELS[sp] || sp}</td>
                          {Object.keys(selectedDataset.summary.class_counts || {}).map(
                            (m) => (
                              <td key={m} className="mono">
                                {byMod[m] ?? 0}
                              </td>
                            )
                          )}
                        </tr>
                      )
                    )}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Level 3: Dataset Technical Details */}
            <CollapsibleSection
              title="Thông tin kỹ thuật"
              subtitle="Mã định danh tập dữ liệu, dấu vân tay SHA-256, phiên bản cấu trúc và cấu hình"
              variant="technical"
              copyText={JSON.stringify(selectedDataset.config, null, 2)}
              downloadName={`${selectedDataset.name}_config.json`}
            >
              <div style={{ fontSize: 13, display: 'grid', gap: 4, marginBottom: 8 }}>
                <div>
                  <strong>Mã tập dữ liệu:</strong>{' '}
                  <code className="mono">{selectedDataset.dataset_id}</code>
                </div>
                <div>
                  <strong>Dấu vân tay SHA-256:</strong>{' '}
                  <code className="mono">{selectedDataset.fingerprint}</code>
                </div>
                <div>
                  <strong>Phiên bản cấu trúc:</strong>{' '}
                  <code className="mono">{selectedDataset.schema_version}</code> •{' '}
                  <strong>Kích thước mỗi nhánh:</strong>{' '}
                  <code className="mono">
                    ({selectedDataset.total_samples}, 2, {selectedDataset.window_length}) float32
                  </code>
                </div>
                <div>
                  <strong>Seed tạo dữ liệu:</strong>{' '}
                  <code className="mono">{selectedDataset.seed ?? '—'}</code>
                </div>
              </div>
            </CollapsibleSection>
          </div>
        )}
      </div>
    </div>
  );
};
