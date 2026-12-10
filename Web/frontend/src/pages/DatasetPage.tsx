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

import React, { useEffect, useRef, useState } from 'react';
import { apiClient } from '../api/client';
import { CollapsibleSection } from '../components/CollapsibleSection';
import { CnnLiveTestStudio } from '../components/CnnLiveTestStudio';
import { ExportMenu } from '../components/ExportMenu';
import { PlotView } from '../components/PlotView';
import { DatasetGenerator } from '../components/DatasetGenerator';
import type {
  CNNRunDetail,
  CNNRunSummary,
  DatasetFrameListItem,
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
  const [pageMode, setPageMode] = useState<'live_test' | 'npz_archive'>('live_test');
  const [cnnRuns, setCnnRuns] = useState<CNNRunSummary[]>([]);
  const [testDetails, setTestDetails] = useState<Partial<Record<'A' | 'B' | 'C', CNNRunDetail>>>({});
  const [testLoadError, setTestLoadError] = useState<string>('');
  const [testRefreshTick, setTestRefreshTick] = useState<number>(0);

  // Upload / Path Validation
  const [uploadNpzFile, setUploadNpzFile] = useState<File | null>(null);
  const [uploadMetaFile, setUploadMetaFile] = useState<File | null>(null);
  const [npzPathInput, setNpzPathInput] = useState<string>('');

  // Selected Dataset & Frame Viewer
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>('');
  const [frameIdInput, setFrameIdInput] = useState<number>(0);
  const [frameView, setFrameView] = useState<DatasetFrameView | null>(null);
  const [frameFilters, setFrameFilters] = useState<{
    datasetId: string;
    mod: string;
    channel: string;
    snr: string;
    split: string;
  }>({ datasetId: '', mod: '', channel: '', snr: '', split: '' });
  const [matchingFrames, setMatchingFrames] = useState<DatasetFrameListItem[]>([]);
  const [totalMatchingFrames, setTotalMatchingFrames] = useState<number | null>(null);
  const [showRefConstellation, setShowRefConstellation] = useState<boolean>(true);
  const [sameAxisRange, setSameAxisRange] = useState<boolean>(true);
  const inspectSeqRef = useRef<number>(0);

  // Status
  const [busy, setBusy] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const selectedDataset: DatasetRecord | null =
    datasets.find((d) => d.dataset_id === selectedDatasetId) || datasets[0] || null;

  const effectiveFilters =
    selectedDataset && frameFilters.datasetId === selectedDataset.dataset_id
      ? frameFilters
      : {
          datasetId: selectedDataset?.dataset_id || '',
          mod: '',
          channel: '',
          snr: '',
          split: '',
        };

  const updateFrameFilter = (
    patch: Partial<{ mod: string; channel: string; snr: string; split: string }>
  ) => {
    if (!selectedDataset) return;
    setFrameFilters({
      ...effectiveFilters,
      ...patch,
      datasetId: selectedDataset.dataset_id,
    });
  };

  const resetFrameFilters = (targetDatasetId?: string) => {
    const dsId = targetDatasetId ?? selectedDataset?.dataset_id ?? '';
    setFrameFilters({ datasetId: dsId, mod: '', channel: '', snr: '', split: '' });
  };

  useEffect(() => {
    if (pageMode !== 'live_test') return;
    let current = true;
    setTestLoadError('');
    apiClient
      .listCnnRuns()
      .then((res) => {
        if (!current) return;
        setCnnRuns(res.items || []);
      })
      .catch((err: Error) => {
        if (current) setTestLoadError(err.message || 'Không thể tải danh sách checkpoint CNN.');
      });
    return () => {
      current = false;
    };
  }, [pageMode, testRefreshTick]);

  const testBranchChoices = (b: 'A' | 'B' | 'C') => {
    const valid = cnnRuns.filter((r) => r.status === 'succeeded' && r.branches.includes(b));
    return [...valid].sort((a, c) => (a.run_id === 'ram_active' ? -1 : c.run_id === 'ram_active' ? 1 : 0));
  };

  const chosenTestIdsKey = JSON.stringify(
    (['A', 'B', 'C'] as const).map((b) => testBranchChoices(b)[0]?.run_id || '')
  );

  useEffect(() => {
    if (pageMode !== 'live_test') return;
    let current = true;
    const branches = ['A', 'B', 'C'] as const;
    const loaded=new Map<string,Promise<CNNRunDetail>>();
    Promise.all(branches.map(async b=>{
      for(const choice of testBranchChoices(b)){
        try{
          if(!loaded.has(choice.run_id))loaded.set(choice.run_id,apiClient.getCnnRun(choice.run_id));
          const detail=await loaded.get(choice.run_id)!;
          if(detail.branch_details[b]?.has_checkpoint)return detail;
        }catch{ /* Try the next saved checkpoint; never fabricate a prediction. */ }
      }
      return null;
    }))
      .then((values) => {
        if (!current) return;
        const next: Partial<Record<'A' | 'B' | 'C', CNNRunDetail>> = {};
        values.forEach((v, i) => {
          if (v) next[branches[i]] = v;
        });
        setTestDetails(next);
      })
      .catch((err: Error) => {
        if (current) setTestLoadError(err.message || 'Không thể tải chi tiết checkpoint CNN.');
      });
    return () => {
      current = false;
    };
  }, [pageMode, chosenTestIdsKey, testRefreshTick]);

  useEffect(() => {
    if (!selectedDatasetId && datasets.length > 0) {
      setSelectedDatasetId(datasets[0].dataset_id);
    }
  }, [datasets, selectedDatasetId]);

  // Load frame preview by explicit frame_id
  const handleInspectFrame = async (dsId?: string, fId?: number) => {
    const targetDs = dsId || selectedDataset?.dataset_id;
    const targetFrame = fId !== undefined ? fId : frameIdInput;
    if (!targetDs) return;
    const reqSeq = ++inspectSeqRef.current;
    setErrorMessage(null);
    try {
      const view = await apiClient.getDatasetFrame(targetDs, Number(targetFrame));
      if (reqSeq === inspectSeqRef.current) {
        setFrameView(view);
      }
    } catch (err: any) {
      if (reqSeq === inspectSeqRef.current) {
        setErrorMessage(err.message || 'Không thể tải khung từ bộ dữ liệu.');
      }
    }
  };

  // Query matching frames whenever dataset or condition filters change
  useEffect(() => {
    inspectSeqRef.current++;
    setFrameView(null);
    setMatchingFrames([]);
    setTotalMatchingFrames(null);
    if (!selectedDataset) return;
    let cancelled = false;
    const dsId = selectedDataset.dataset_id;
    const minFrame = selectedDataset.summary?.frame_id_min ?? 0;

    apiClient
      .listDatasetFrames(dsId, {
        mod_type: effectiveFilters.mod || undefined,
        channel_type: effectiveFilters.channel || undefined,
        snr_db: effectiveFilters.snr !== '' ? Number(effectiveFilters.snr) : undefined,
        split: effectiveFilters.split || undefined,
        limit: 500,
      })
      .then((res) => {
        if (cancelled) return;
        setMatchingFrames(res.items || []);
        setTotalMatchingFrames(res.total_matching);
        if (res.items && res.items.length > 0) {
          const firstFid = res.items[0].frame_id;
          setFrameIdInput(firstFid);
          handleInspectFrame(dsId, firstFid);
        } else {
          setFrameView(null);
        }
      })
      .catch(() => {
        if (cancelled) return;
        setMatchingFrames([]);
        setTotalMatchingFrames(null);
        setFrameIdInput(minFrame);
        handleInspectFrame(dsId, minFrame);
      });

    return () => {
      cancelled = true;
    };
  }, [
    selectedDataset?.dataset_id,
    effectiveFilters.mod,
    effectiveFilters.channel,
    effectiveFilters.snr,
    effectiveFilters.split,
  ]);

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

  const formatSnrSummary = (snrs?: number[]): string => {
    if (!snrs || snrs.length === 0) return '—';
    if (snrs.length <= 4) return `${snrs.join(', ')} dB`;
    return `${snrs[0]} đến ${snrs[snrs.length - 1]} dB (${snrs.length} mức)`;
  };

  const branchALen = frameView?.branches.A.normalized?.length || 128;
  const branchASampleIndices = Array.from({ length: branchALen }, (_, i) => i);

  const chosenTestIds: string[] = JSON.parse(chosenTestIdsKey);

  return (
    <div>
      <div className="sub-tabs" style={{ marginBottom: 14 }}>
        <button
          type="button"
          className={`sub-tab-btn ${pageMode === 'live_test' ? 'active' : ''}`}
          onClick={() => setPageMode('live_test')}
        >
          Sinh dữ liệu Test (RAM/GPU)
        </button>
        <button
          type="button"
          className={`sub-tab-btn ${pageMode === 'npz_archive' ? 'active' : ''}`}
          onClick={() => setPageMode('npz_archive')}
        >
          Kho tệp .npz (Lưu đĩa / Kiểm định)
        </button>
      </div>

      {pageMode === 'live_test' ? (
        <div>
          <section className="card" style={{ marginBottom: 14 }}>
            <div className="card-header">
              <div>
                <h3 className="card-title">Bộ trọng số tốt nhất đang dùng để Test (A · B · C)</h3>
                <p className="card-subtitle">
                  Tự động nạp file <code>best.pt</code> tốt nhất của từng nhánh (ưu tiên bộ trọng số RAM hiện hành).
                </p>
              </div>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setTestRefreshTick((t) => t + 1)}
              >
                Làm mới
              </button>
            </div>
            {testLoadError && <p role="alert">{testLoadError}</p>}
            <div className="experiment-grid">
              {(['A', 'B', 'C'] as const).map((b, idx) => {
                const runId = testDetails[b]?.run_id || chosenTestIds[idx];
                const bInfo = testDetails[b]?.branch_details[b];
                return (
                  <article key={b} className="card" style={{ marginBottom: 0 }}>
                    <strong>Nhánh {b}</strong>
                    <p style={{ margin: '6px 0 2px' }}>
                      {bInfo?.has_checkpoint
                        ? `best.pt tại epoch ${bInfo.best_epoch ?? '—'} · ${(bInfo.total_generated_frames || 0).toLocaleString('vi-VN')} khung đã học`
                        : 'Chưa có trọng số'}
                    </p>
                    <small style={{ color: '#64748b' }}>
                      {runId === 'ram_active'
                        ? 'Nguồn: Bộ trọng số RAM hiện hành'
                        : runId
                        ? 'Nguồn: Checkpoint đã lưu trước đó'
                        : 'Hãy huấn luyện ở tab Nhận dạng CNN'}
                    </small>
                  </article>
                );
              })}
            </div>
          </section>

        </div>
      ) : (
        <div className="dataset-archive">
      {/* LEFT PANEL: Generator & External Validator */}
      <div className="control-panel">
        <DatasetGenerator compactTest activeConfig={activeConfig} onDatasetsChanged={onDatasetsChanged} onCreated={(run) => {
          onRunCompleted(run);
          if (run.dataset_id) setSelectedDatasetId(run.dataset_id);
        }} />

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
                    <th>Cấu hình lưu</th>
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
                        onClick={() => {
                          resetFrameFilters(ds.dataset_id);
                          setSelectedDatasetId(ds.dataset_id);
                        }}
                      >
                        <td style={{ fontWeight: 700 }}>{ds.name}</td>
                        <td className="mono" style={{ fontSize: 12.5 }}>
                          FFT {ds.config?.nfft ?? 64} · CP {ds.config?.cp_length ?? 16} · L={ds.window_length}
                          {ds.config?.allow_isi ? ' · ISI' : ''}
                          {ds.seed !== null && ds.seed !== undefined ? ` · seed ${ds.seed}` : ''}
                        </td>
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
                                resetFrameFilters(ds.dataset_id);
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
        {selectedDataset && (() => {
          const availableMods = Object.keys(selectedDataset.summary?.class_counts || {});
          const availableChannels = Object.keys(selectedDataset.summary?.channel_counts || {});
          const availableSnrs = selectedDataset.summary?.snr_values || [];
          const hasActiveFilters = Boolean(
            effectiveFilters.mod ||
              effectiveFilters.channel ||
              effectiveFilters.snr !== '' ||
              effectiveFilters.split
          );
          const currentMatchIdx = matchingFrames.findIndex(
            (item) => item.frame_id === (frameView?.frame_id ?? frameIdInput)
          );

          return (
          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">Xem một khung</h3>
                <p className="card-subtitle">
                  Tập dữ liệu đang chọn: <strong>{selectedDataset.name}</strong> (Chỉ số khung từ{' '}
                  {selectedDataset.summary.frame_id_min} đến {selectedDataset.summary.frame_id_max})
                </p>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                <label className="form-label" style={{ marginBottom: 0 }}>
                  Gõ nhanh chỉ số:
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

            {/* Condition Filter Bar (Modulation x Channel x SNR x Split) */}
            <div
              style={{
                background: '#f8fafc',
                border: '1px solid #e2e8f0',
                borderRadius: 8,
                padding: '10px 12px',
                marginBottom: 14,
              }}
            >
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))',
                  gap: 10,
                  alignItems: 'end',
                }}
              >
                <div>
                  <label className="form-label" style={{ fontSize: 12.5 }}>
                    Lọc theo điều chế
                  </label>
                  <select
                    className="form-select"
                    value={effectiveFilters.mod}
                    onChange={(e) => updateFrameFilter({ mod: e.target.value })}
                  >
                    <option value="">Tất cả điều chế</option>
                    {availableMods.map((m) => (
                      <option key={m} value={m}>
                        {m}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="form-label" style={{ fontSize: 12.5 }}>
                    Lọc theo kênh truyền
                  </label>
                  <select
                    className="form-select"
                    value={effectiveFilters.channel}
                    onChange={(e) => updateFrameFilter({ channel: e.target.value })}
                  >
                    <option value="">Tất cả kênh</option>
                    {availableChannels.map((ch) => (
                      <option key={ch} value={ch}>
                        {formatChannel(ch)}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="form-label" style={{ fontSize: 12.5 }}>
                    Lọc theo mức SNR
                  </label>
                  <select
                    className="form-select"
                    value={effectiveFilters.snr}
                    onChange={(e) => updateFrameFilter({ snr: e.target.value })}
                  >
                    <option value="">Tất cả mức SNR</option>
                    {availableSnrs.map((s) => (
                      <option key={s} value={String(s)}>
                        {s} dB
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="form-label" style={{ fontSize: 12.5 }}>
                    Lọc theo tập (Split)
                  </label>
                  <select
                    className="form-select"
                    value={effectiveFilters.split}
                    onChange={(e) => updateFrameFilter({ split: e.target.value })}
                  >
                    <option value="">Tất cả (Train / Val / Test)</option>
                    <option value="train">Train</option>
                    <option value="val">Validation</option>
                    <option value="test">Test</option>
                  </select>
                </div>
              </div>

              {/* Matching Frame Selector + Prev/Next */}
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 10,
                  marginTop: 10,
                  paddingTop: 10,
                  borderTop: '1px solid #e2e8f0',
                  flexWrap: 'wrap',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, flex: '1 1 320px', flexWrap: 'wrap' }}>
                  <span style={{ fontSize: 13, color: '#334155', fontWeight: 600 }}>
                    Khung khớp tổ hợp ({totalMatchingFrames === null ? '—' : `${totalMatchingFrames} khung`}):
                  </span>
                  {totalMatchingFrames === null ? (
                    <span style={{ fontSize: 13, color: '#dc2626', fontWeight: 500 }}>
                      Chưa nạp API lọc khung — hãy bấm Ctrl+C và chạy lại cửa sổ Backend PowerShell!
                    </span>
                  ) : matchingFrames.length > 0 ? (
                    <>
                      <select
                        className="form-select mono"
                        style={{ maxWidth: 360, flex: '1 1 240px' }}
                        value={
                          matchingFrames.some((f) => f.frame_id === (frameView?.frame_id ?? frameIdInput))
                            ? frameView?.frame_id ?? frameIdInput
                            : matchingFrames[0].frame_id
                        }
                        onChange={(e) => {
                          const nextFid = Number(e.target.value);
                          setFrameIdInput(nextFid);
                          handleInspectFrame(selectedDataset.dataset_id, nextFid);
                        }}
                      >
                        {matchingFrames.map((f) => (
                          <option key={f.frame_id} value={f.frame_id}>
                            Khung #{f.frame_id} — {f.mod_type} • {formatChannel(f.channel_type)} @ {f.snr_nominal_db} dB ({SPLIT_LABELS[f.split_name] || f.split_name})
                          </option>
                        ))}
                      </select>
                      <button
                        type="button"
                        className="btn btn-sm"
                        disabled={currentMatchIdx <= 0}
                        onClick={() => {
                          if (currentMatchIdx > 0) {
                            const prevFid = matchingFrames[currentMatchIdx - 1].frame_id;
                            setFrameIdInput(prevFid);
                            handleInspectFrame(selectedDataset.dataset_id, prevFid);
                          }
                        }}
                      >
                        ◀ Trước
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm"
                        disabled={currentMatchIdx < 0 || currentMatchIdx >= matchingFrames.length - 1}
                        onClick={() => {
                          if (currentMatchIdx >= 0 && currentMatchIdx < matchingFrames.length - 1) {
                            const nextFid = matchingFrames[currentMatchIdx + 1].frame_id;
                            setFrameIdInput(nextFid);
                            handleInspectFrame(selectedDataset.dataset_id, nextFid);
                          }
                        }}
                      >
                        Sau ▶
                      </button>
                    </>
                  ) : (
                    <span style={{ fontSize: 13, color: '#b45309' }}>
                      Không có khung nào thuộc tổ hợp này trong bộ dữ liệu.
                    </span>
                  )}
                </div>

                {hasActiveFilters && (
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => resetFrameFilters(selectedDataset.dataset_id)}
                  >
                    Xóa bộ lọc
                  </button>
                )}
              </div>

              {/* Display Overlay Controls */}
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 18,
                  marginTop: 8,
                  paddingTop: 8,
                  borderTop: '1px dashed #cbd5e1',
                  fontSize: 13,
                  color: '#334155',
                  flexWrap: 'wrap',
                }}
              >
                <label style={{ display: 'flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
                  <input
                    type="checkbox"
                    checked={showRefConstellation}
                    onChange={(e) => setShowRefConstellation(e.target.checked)}
                  />
                  <span>
                    <strong>Hiện chòm sao chuẩn (+) trên Nhánh B & C</strong>{' '}
                    <span style={{ color: '#64748b' }}>
                      (chỉ hiển thị đối chiếu trực quan, không đưa vào huấn luyện CNN)
                    </span>
                  </span>
                </label>

                <label style={{ display: 'flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
                  <input
                    type="checkbox"
                    checked={sameAxisRange}
                    onChange={(e) => setSameAxisRange(e.target.checked)}
                  />
                  <span>Cùng giới hạn trục [-1.8, 1.8]</span>
                </label>
              </div>
            </div>

            {!frameView && matchingFrames.length === 0 && totalMatchingFrames === 0 && (
              <div className="banner" style={{ background: '#fffbeb', borderColor: '#fcd34d', color: '#92400e' }}>
                <span>
                  Tổ hợp đang chọn hiện có <strong>0 khung</strong> (ví dụ tập Test của bộ dữ liệu này đang rỗng). Hãy đổi điều kiện lọc hoặc bấm <strong>"Xóa bộ lọc"</strong>.
                </span>
              </div>
            )}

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
                      fixedRange={sameAxisRange ? [-1.8, 1.8] : undefined}
                      exportFilename={`dataset_frame_${frameView.frame_id}_branch_B_constellation`}
                      data={[
                        {
                          x: frameView.branches.B.normalized?.i || [],
                          y: frameView.branches.B.normalized?.q || [],
                          type: 'scatter',
                          mode: 'markers',
                          name: 'Nhánh B',
                          marker: { color: '#ea580c', size: 6, opacity: 0.82 },
                        },
                        ...(showRefConstellation &&
                        frameView.branches.B.reference_in_normalized_coords
                          ? [
                              {
                                x: frameView.branches.B.reference_in_normalized_coords.i,
                                y: frameView.branches.B.reference_in_normalized_coords.q,
                                type: 'scatter',
                                mode: 'markers',
                                name: 'Chòm sao chuẩn (+)',
                                marker: {
                                  color: '#0f172a',
                                  size: 9,
                                  symbol: 'cross-thin',
                                  line: { width: 2, color: '#0f172a' },
                                },
                              },
                            ]
                          : []),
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
                      fixedRange={sameAxisRange ? [-1.8, 1.8] : undefined}
                      exportFilename={`dataset_frame_${frameView.frame_id}_branch_C_constellation`}
                      data={[
                        {
                          x: frameView.branches.C.normalized?.i || [],
                          y: frameView.branches.C.normalized?.q || [],
                          type: 'scatter',
                          mode: 'markers',
                          name: 'Nhánh C',
                          marker: { color: '#7c3aed', size: 6, opacity: 0.82 },
                        },
                        ...(showRefConstellation &&
                        frameView.branches.C.reference_in_normalized_coords
                          ? [
                              {
                                x: frameView.branches.C.reference_in_normalized_coords.i,
                                y: frameView.branches.C.reference_in_normalized_coords.q,
                                type: 'scatter',
                                mode: 'markers',
                                name: 'Chòm sao chuẩn (+)',
                                marker: {
                                  color: '#0f172a',
                                  size: 9,
                                  symbol: 'cross-thin',
                                  line: { width: 2, color: '#0f172a' },
                                },
                              },
                            ]
                          : []),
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
          );
        })()}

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
      )}
      <div hidden={pageMode!=='live_test'}><CnnLiveTestStudio details={testDetails} datasets={datasets}/></div>
    </div>
  );
};
