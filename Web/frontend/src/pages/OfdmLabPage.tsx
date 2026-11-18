/**
 * Screen 6.2: OFDM Physical Layer Workbench (`Web/frontend/src/pages/OfdmLabPage.tsx`).
 * Refined per `Web/ofdm_cnn_ui_refinement_prompt.md`:
 * - Compact left selector with Basic Form + read-only derived parameters + collapsible Advanced/JSON options.
 * - Scientifically accurate A (time-domain after CP removal), B (frequency-domain after FFT),
 *   and C (frequency-domain after LS + regularized ZF equalization) visualizations.
 * - No QPSK/QAM constellation overlay on time-domain Branch A; matching coordinate scale on B/C reference constellation.
 * - Honest BER=0 handling on log scale (never plots BER=0 as a fake positive BER measurement).
 */

import React, { useEffect, useMemo, useState } from 'react';
import { apiClient } from '../api/client';
import { CollapsibleSection } from '../components/CollapsibleSection';
import { ExportMenu } from '../components/ExportMenu';
import { PlotView } from '../components/PlotView';
import type {
  DerivedParameters,
  FieldValidationError,
  OFDMConfigData,
  RunRecord,
  SavedConfigPreset,
  SingleFrameSummary,
  SubcarrierCell,
} from '../types/api';
import { formatChannel } from '../utils/labels';

interface OfdmLabPageProps {
  activeConfig: OFDMConfigData;
  activeDerived: DerivedParameters;
  onConfigValidated: (cfg: OFDMConfigData, derived: DerivedParameters) => void;
  latestSingleFrameRun: RunRecord | null;
  latestSnrSweepRun: RunRecord | null;
  onRunCompleted: (run: RunRecord) => void;
  onOpenGlossary: (id?: string) => void;
}

export const OfdmLabPage: React.FC<OfdmLabPageProps> = ({
  activeConfig,
  onConfigValidated,
  latestSingleFrameRun,
  latestSnrSweepRun,
  onRunCompleted,
  onOpenGlossary,
}) => {
  // Synchronized Configuration State across Basic Form, Advanced Form, and JSON Editor
  const [draftConfig, setDraftConfig] = useState<OFDMConfigData>(activeConfig);
  const [validationErrors, setValidationErrors] = useState<FieldValidationError[]>([]);
  const [validationBanner, setValidationBanner] = useState<string | null>(null);
  const [presets, setPresets] = useState<SavedConfigPreset[]>([]);
  const [presetName, setPresetName] = useState<string>('');
  const [rawJsonMode, setRawJsonMode] = useState<boolean>(false);
  const [rawJsonText, setRawJsonText] = useState<string>(() =>
    JSON.stringify(activeConfig, null, 2)
  );

  // Single-Frame Simulation Controls
  const [modType, setModType] = useState<string>('16QAM');
  const [channelType, setChannelType] = useState<string>('rayleigh');
  const [snrDb, setSnrDb] = useState<number>(15);
  const [frameId, setFrameId] = useState<number>(1);

  // SNR Sweep Controls
  const [sweepChannel, setSweepChannel] = useState<string>('rayleigh');
  const [sweepFramesPerPoint, setSweepFramesPerPoint] = useState<number>(10);
  const [sweepSnrText, setSweepSnrText] = useState<string>('-5, 0, 5, 10, 15, 20');
  const [useLogScaleBer, setUseLogScaleBer] = useState<boolean>(true);

  // Active Inspector Tab
  const [activeSubTab, setActiveSubTab] = useState<
    'grid' | 'time' | 'abc' | 'channel' | 'snr_sweep'
  >('abc');

  // Subcarrier Grid State
  const [selectedCell, setSelectedCell] = useState<{
    k: number;
    preambleBpsk: number;
    cell: SubcarrierCell;
  } | null>(null);
  const [selectedSymbolCol, setSelectedSymbolCol] = useState<number>(0);

  // Time Domain State
  const [selectedSymbolIdx, setSelectedSymbolIdx] = useState<number>(0);

  // A/B/C Tab Display State
  const [signalDomainMode, setSignalDomainMode] = useState<'normalized' | 'raw'>('normalized');
  const [lockAxisBounds, setLockAxisBounds] = useState<boolean>(true);
  const [showRefConstellation, setShowRefConstellation] = useState<boolean>(true);

  // Execution State
  const [busyJob, setBusyJob] = useState<string | null>(null);
  const [execError, setExecError] = useState<string | null>(null);

  useEffect(() => {
    setDraftConfig(activeConfig);
    setRawJsonText(JSON.stringify(activeConfig, null, 2));
  }, [activeConfig]);

  useEffect(() => {
    apiClient
      .listPresets()
      .then(setPresets)
      .catch(() => {});
  }, []);

  // Helper to update draftConfig and keep rawJsonText in sync
  const updateDraftConfig = (updater: (prev: OFDMConfigData) => OFDMConfigData) => {
    setDraftConfig((prev) => {
      const next = updater(prev);
      setRawJsonText(JSON.stringify(next, null, 2));
      return next;
    });
    setValidationBanner(null);
  };

  // Toggle between Form mode and JSON mode without losing edits
  const handleToggleJsonMode = () => {
    if (rawJsonMode) {
      try {
        const parsed = JSON.parse(rawJsonText);
        if (parsed && typeof parsed === 'object') {
          const nfftVal = Number(parsed.nfft ?? draftConfig.nfft);
          const numPayVal = Number(
            parsed.num_payload_symbols ?? draftConfig.num_payload_symbols
          );
          const synced: OFDMConfigData = {
            ...draftConfig,
            ...parsed,
            payload_window_length:
              Number.isFinite(nfftVal) && Number.isFinite(numPayVal)
                ? nfftVal * numPayVal
                : draftConfig.payload_window_length,
          };
          setDraftConfig(synced);
          setRawJsonText(JSON.stringify(synced, null, 2));
          setValidationErrors([]);
        }
      } catch (err: any) {
        setValidationErrors([
          {
            field: '_json',
            reason: `JSON chưa đúng cú pháp: ${err.message}`,
            suggestion: 'Sửa lỗi cú pháp JSON trước khi quay lại biểu mẫu.',
          },
        ]);
        return;
      }
      setRawJsonMode(false);
    } else {
      setRawJsonText(JSON.stringify(draftConfig, null, 2));
      setRawJsonMode(true);
    }
  };

  const frameSummary: SingleFrameSummary | null = useMemo(() => {
    if (!latestSingleFrameRun || !latestSingleFrameRun.summary?.has_diagnostics) {
      return null;
    }
    return latestSingleFrameRun.summary as SingleFrameSummary;
  }, [latestSingleFrameRun]);

  // Read-only derived numbers computed directly from draftConfig
  const draftDerivedSummary = useMemo(() => {
    const nfft = Number(draftConfig.nfft) || 64;
    const cp = Number(draftConfig.cp_length) || 0;
    const mPay = Number(draftConfig.num_payload_symbols) || 2;
    const windowL = nfft * mPay;
    const samplesPerSym = nfft + cp;
    const totalFrameSamples = (1 + mPay) * samplesPerSym;
    return {
      windowL,
      samplesPerSym,
      totalFrameSamples,
    };
  }, [draftConfig.nfft, draftConfig.cp_length, draftConfig.num_payload_symbols]);

  // Detect whether draftConfig or single-frame parameters differ from the currently displayed result
  const isResultStale = useMemo(() => {
    if (!frameSummary) return false;
    const cfgChanged =
      JSON.stringify(draftConfig) !== JSON.stringify(frameSummary.config);
    const simParamsChanged =
      modType !== frameSummary.mod_type ||
      channelType !== frameSummary.channel_type ||
      Number(snrDb) !== Number(frameSummary.meta?.snr_nominal_db) ||
      Number(frameId) !== Number(frameSummary.frame_id);
    return cfgChanged || simParamsChanged;
  }, [draftConfig, frameSummary, modType, channelType, snrDb, frameId]);

  const handleLoadBaseline = async () => {
    setExecError(null);
    setValidationErrors([]);
    const res = await apiClient.getBaselineConfig();
    if (res.config) {
      setDraftConfig(res.config);
      setRawJsonText(JSON.stringify(res.config, null, 2));
      onConfigValidated(res.config, res.derived);
      setValidationBanner('Đã khôi phục cấu hình chuẩn.');
    }
  };

  const handleValidateDraft = async (): Promise<OFDMConfigData | null> => {
    setExecError(null);
    setValidationBanner(null);
    let candidateObj: any = draftConfig;
    if (rawJsonMode) {
      try {
        candidateObj = JSON.parse(rawJsonText);
      } catch (err: any) {
        setValidationErrors([
          {
            field: 'JSON',
            reason: `Lỗi cú pháp JSON: ${err.message}`,
            suggestion: 'Kiểm tra dấu ngoặc kép, dấu phẩy và cấu trúc JSON.',
          },
        ]);
        return null;
      }
    }
    const res = await apiClient.validateConfig(candidateObj);
    if (!res.valid || !res.config) {
      setValidationErrors(res.errors || []);
      return null;
    }
    setValidationErrors([]);
    setDraftConfig(res.config);
    setRawJsonText(JSON.stringify(res.config, null, 2));
    onConfigValidated(res.config, res.derived);
    return res.config;
  };

  const handleSavePreset = async () => {
    const validCfg = await handleValidateDraft();
    if (!validCfg) return;
    const name =
      presetName.trim() || `Cấu hình lưu (${new Date().toLocaleTimeString('vi-VN')})`;
    try {
      const saved = await apiClient.savePreset(
        name,
        `FFT ${validCfg.nfft}, CP ${validCfg.cp_length}, Seed ${validCfg.seed}`,
        validCfg
      );
      setPresets((prev) => [saved, ...prev]);
      setPresetName('');
      setValidationBanner(`Đã lưu bản sao cấu hình "${saved.name}".`);
    } catch (err: any) {
      setExecError(err.message);
    }
  };

  const handleExportConfigJson = () => {
    const blob = new Blob([JSON.stringify(draftConfig, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `cau_hinh_ofdm_seed_${draftConfig.seed}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImportConfigFile = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = async () => {
      try {
        const parsed = JSON.parse(String(reader.result));
        setRawJsonText(JSON.stringify(parsed, null, 2));
        const res = await apiClient.validateConfig(parsed);
        if (!res.valid || !res.config) {
          setValidationErrors(res.errors || []);
        } else {
          setValidationErrors([]);
          setDraftConfig(res.config);
          onConfigValidated(res.config, res.derived);
          setValidationBanner(`Đã nạp tệp cấu hình "${file.name}".`);
        }
      } catch (err: any) {
        setValidationErrors([
          {
            field: 'Tệp JSON',
            reason: `Tệp không đúng định dạng JSON: ${err.message}`,
            suggestion: 'Chọn một tệp cấu hình .json hợp lệ.',
          },
        ]);
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const handleRunSingleFrame = async () => {
    const validCfg = await handleValidateDraft();
    if (!validCfg) return;
    setBusyJob('single_frame');
    setExecError(null);
    try {
      const { run } = await apiClient.createJob(
        'single_frame',
        {
          config: validCfg,
          mod_type: modType,
          channel_type: channelType,
          snr_db: Number(snrDb),
          frame_id: Math.max(1, Number(frameId)),
        },
        true
      );
      onRunCompleted(run);
      if (activeSubTab === 'snr_sweep') {
        setActiveSubTab('abc');
      }
    } catch (err: any) {
      setExecError(err.message || 'Không thể chạy mô phỏng khung. Vui lòng kiểm tra lại tham số.');
    } finally {
      setBusyJob(null);
    }
  };

  const handleRunSnrSweep = async () => {
    const validCfg = await handleValidateDraft();
    if (!validCfg) return;
    const snrList = sweepSnrText
      .split(',')
      .map((s) => Number(s.trim()))
      .filter((n) => !Number.isNaN(n));
    if (snrList.length === 0) {
      setExecError('Dải SNR không hợp lệ. Hãy nhập các giá trị số cách nhau bởi dấu phẩy.');
      return;
    }
    setBusyJob('snr_sweep');
    setExecError(null);
    try {
      const { run } = await apiClient.createJob(
        'snr_sweep',
        {
          config: validCfg,
          snr_list: snrList,
          modulations: validCfg.modulations,
          channel_type: sweepChannel,
          num_frames_per_point: Number(sweepFramesPerPoint),
        },
        true
      );
      onRunCompleted(run);
      setActiveSubTab('snr_sweep');
    } catch (err: any) {
      setExecError(err.message || 'Lỗi khi chạy quét SNR.');
    } finally {
      setBusyJob(null);
    }
  };

  // Common axis bounds for B and C constellations when locked
  const sharedBCConstellationRange: [number, number] | null = useMemo(() => {
    if (!lockAxisBounds || !frameSummary) return null;
    const bData = frameSummary.branches.B;
    const cData = frameSummary.branches.C;
    const bSig = signalDomainMode === 'raw' && bData.raw ? bData.raw : bData.normalized;
    const cSig = signalDomainMode === 'raw' && cData.raw ? cData.raw : cData.normalized;

    let maxAbs = 1.4;
    for (const sig of [bSig, cSig]) {
      if (!sig) continue;
      for (const v of sig.i) {
        if (v !== null && Number.isFinite(v)) maxAbs = Math.max(maxAbs, Math.abs(v) * 1.1);
      }
      for (const v of sig.q) {
        if (v !== null && Number.isFinite(v)) maxAbs = Math.max(maxAbs, Math.abs(v) * 1.1);
      }
    }
    const rounded = Math.ceil(Math.min(maxAbs, 4.5) * 10) / 10;
    return [-rounded, rounded];
  }, [lockAxisBounds, frameSummary, signalDomainMode]);

  const activeArtifacts =
    activeSubTab === 'snr_sweep'
      ? latestSnrSweepRun?.artifacts || []
      : latestSingleFrameRun?.artifacts || [];

  return (
    <div className="workbench-layout">
      {/* LEFT COLUMN: Compact Parameter Selector + Prominent "Chạy mô phỏng" Button */}
      <div>
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Thiết lập Mô phỏng Phát – Thu</h3>
            </div>
          </div>

          {/* Basic Form: Modulation, Channel, SNR, FFT, CP, Data Symbols */}
          <div className="form-group">
            <label className="form-label">Điều chế</label>
            <select
              className="form-select"
              value={modType}
              onChange={(e) => setModType(e.target.value)}
            >
              {draftConfig.modulations.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </div>

          <div className="form-group">
            <label className="form-label">Mô hình kênh</label>
            <select
              className="form-select"
              value={channelType}
              onChange={(e) => setChannelType(e.target.value)}
            >
              {draftConfig.channel_types.map((ch) => (
                <option key={ch} value={ch}>
                  {formatChannel(ch)}
                </option>
              ))}
            </select>
          </div>

          <div className="form-group">
            <label className="form-label">Tỉ số tín hiệu trên nhiễu — SNR (dB)</label>
            <input
              type="number"
              step="1"
              min="-20"
              max="40"
              className="form-input mono"
              value={snrDb}
              onChange={(e) => setSnrDb(Number(e.target.value))}
            />
          </div>

          <div className="grid-2">
            <div className="form-group">
              <label className="form-label">
                <span>Số sóng mang FFT</span>
                <button
                  type="button"
                  className="help-chip"
                  onClick={() => onOpenGlossary('fft_ifft_axis')}
                >
                  ?
                </button>
              </label>
              <input
                type="number"
                className="form-input mono"
                value={draftConfig.nfft}
                onChange={(e) => {
                  const nfft = Number(e.target.value);
                  updateDraftConfig((prev) => ({
                    ...prev,
                    nfft,
                    payload_window_length: nfft * prev.num_payload_symbols,
                  }));
                }}
              />
            </div>

            <div className="form-group">
              <label className="form-label">
                <span>Độ dài CP</span>
                <button
                  type="button"
                  className="help-chip"
                  onClick={() => onOpenGlossary('cyclic_prefix')}
                >
                  ?
                </button>
              </label>
              <input
                type="number"
                className="form-input mono"
                value={draftConfig.cp_length}
                onChange={(e) =>
                  updateDraftConfig((prev) => ({
                    ...prev,
                    cp_length: Number(e.target.value),
                  }))
                }
              />
            </div>
          </div>

          <div className="form-group">
            <label className="form-label">
              <span>Số ký hiệu dữ liệu / khung</span>
              <button
                type="button"
                className="help-chip"
                onClick={() => onOpenGlossary('symbol_vs_sample')}
              >
                ?
              </button>
            </label>
            <input
              type="number"
              min="1"
              max="16"
              className="form-input mono"
              value={draftConfig.num_payload_symbols}
              onChange={(e) => {
                const numPayload = Number(e.target.value);
                updateDraftConfig((prev) => ({
                  ...prev,
                  num_payload_symbols: numPayload,
                  payload_window_length: prev.nfft * numPayload,
                }));
              }}
            />
          </div>

          {/* Read-only Derived Parameters */}
          <div
            style={{
              background: '#f8fafc',
              border: '1px solid #e2e8f0',
              borderRadius: 6,
              padding: '9px 11px',
              marginBottom: 12,
              fontSize: 12.5,
              color: '#334155',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span>Cửa sổ dữ liệu (L):</span>
              <strong className="mono">{draftDerivedSummary.windowL} mẫu</strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: 3 }}>
              <span>Tổng số mẫu toàn khung:</span>
              <strong className="mono">{draftDerivedSummary.totalFrameSamples} mẫu</strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: 3 }}>
              <span>Chuẩn biến đổi FFT (cố định):</span>
              <strong className="mono">{draftConfig.fft_norm}</strong>
            </div>
          </div>

          {/* Single Prominent Primary Action Button */}
          <button
            type="button"
            className="btn btn-primary"
            style={{ width: '100%', padding: '10px 14px', fontSize: 14.5 }}
            disabled={busyJob !== null}
            onClick={handleRunSingleFrame}
          >
            {busyJob === 'single_frame' ? 'Đang chạy mô phỏng...' : 'Chạy mô phỏng'}
          </button>

          {validationBanner && (
            <div className="banner banner-pass" style={{ marginTop: 10, marginBottom: 0 }}>
              <span>{validationBanner}</span>
            </div>
          )}

          {validationErrors.length > 0 && (
            <div
              className="banner banner-error"
              style={{ marginTop: 10, marginBottom: 0, display: 'block' }}
            >
              <div style={{ fontWeight: 700, marginBottom: 4 }}>
                Cấu hình chưa hợp lệ:
              </div>
              <ul style={{ margin: 0, paddingLeft: 18 }}>
                {validationErrors.map((err, idx) => (
                  <li key={idx} style={{ marginBottom: 4 }}>
                    <strong>{err.field}</strong>: {err.reason}{' '}
                    <span style={{ color: '#7f1d1d' }}>({err.suggestion})</span>
                  </li>
                ))}
              </ul>
            </div>
          )}

          {/* Collapsible Level 2: Advanced Options & Configuration Management */}
          <CollapsibleSection
            title="Tùy chọn nâng cao"
            subtitle="Hạt giống, hệ số ổn định, số đường truyền và nhập/xuất cấu hình"
            variant="advanced"
          >
            <div className="grid-2">
              <div className="form-group">
                <label className="form-label">
                  <span>Chỉ số khung</span>
                  <button
                    type="button"
                    className="help-chip"
                    onClick={() => onOpenGlossary('seed_reproducibility')}
                  >
                    ?
                  </button>
                </label>
                <input
                  type="number"
                  min="1"
                  max="1000"
                  className="form-input mono"
                  value={frameId}
                  onChange={(e) => setFrameId(Number(e.target.value))}
                />
              </div>

              <div className="form-group">
                <label className="form-label">Số đường truyền (tap)</label>
                <input
                  type="number"
                  min="1"
                  max="64"
                  className="form-input mono"
                  value={draftConfig.num_taps}
                  onChange={(e) =>
                    updateDraftConfig((prev) => ({
                      ...prev,
                      num_taps: Number(e.target.value),
                    }))
                  }
                />
              </div>

              <div className="form-group">
                <label className="form-label">
                  <span>Hạt giống ngẫu nhiên</span>
                  <button
                    type="button"
                    className="help-chip"
                    onClick={() => onOpenGlossary('seed_reproducibility')}
                  >
                    ?
                  </button>
                </label>
                <input
                  type="number"
                  className="form-input mono"
                  value={draftConfig.seed}
                  onChange={(e) =>
                    updateDraftConfig((prev) => ({
                      ...prev,
                      seed: Number(e.target.value),
                    }))
                  }
                />
              </div>

              <div className="form-group">
                <label className="form-label">
                  <span>Hạt giống dẫn đường</span>
                  <button
                    type="button"
                    className="help-chip"
                    onClick={() => onOpenGlossary('bpsk_preamble')}
                  >
                    ?
                  </button>
                </label>
                <input
                  type="number"
                  className="form-input mono"
                  value={draftConfig.preamble_seed}
                  onChange={(e) =>
                    updateDraftConfig((prev) => ({
                      ...prev,
                      preamble_seed: Number(e.target.value),
                    }))
                  }
                />
              </div>

              <div className="form-group">
                <label className="form-label">
                  <span>Hệ số ổn định cân bằng</span>
                  <button
                    type="button"
                    className="help-chip"
                    onClick={() => onOpenGlossary('zf_vs_norm_epsilon')}
                  >
                    ?
                  </button>
                </label>
                <input
                  type="number"
                  step="any"
                  className="form-input mono"
                  value={draftConfig.zf_epsilon}
                  onChange={(e) =>
                    updateDraftConfig((prev) => ({
                      ...prev,
                      zf_epsilon: Number(e.target.value),
                    }))
                  }
                />
              </div>

              <div className="form-group">
                <label className="form-label">
                  <span>Hệ số ổn định chuẩn hóa</span>
                  <button
                    type="button"
                    className="help-chip"
                    onClick={() => onOpenGlossary('zf_vs_norm_epsilon')}
                  >
                    ?
                  </button>
                </label>
                <input
                  type="number"
                  step="any"
                  className="form-input mono"
                  value={draftConfig.norm_epsilon}
                  onChange={(e) =>
                    updateDraftConfig((prev) => ({
                      ...prev,
                      norm_epsilon: Number(e.target.value),
                    }))
                  }
                />
              </div>
            </div>

            <div className="form-group">
              <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13 }}>
                <input
                  type="checkbox"
                  checked={draftConfig.allow_isi}
                  onChange={(e) =>
                    updateDraftConfig((prev) => ({
                      ...prev,
                      allow_isi: e.target.checked,
                    }))
                  }
                />
                <span>Cho phép cấu hình gây nhiễu liên ký hiệu (CP ngắn hơn độ trễ kênh)</span>
              </label>
            </div>

            {presets.length > 0 && (
              <div className="form-group">
                <label className="form-label">Nạp bản sao cấu hình đã lưu</label>
                <select
                  className="form-select"
                  defaultValue=""
                  onChange={(e) => {
                    const found = presets.find((p) => p.config_id === e.target.value);
                    if (found) {
                      setDraftConfig(found.config);
                      setRawJsonText(JSON.stringify(found.config, null, 2));
                      setValidationErrors([]);
                    }
                  }}
                >
                  <option value="">-- Chọn bản sao cấu hình --</option>
                  {presets.map((p) => (
                    <option key={p.config_id} value={p.config_id}>
                      {p.name} ({p.description})
                    </option>
                  ))}
                </select>
              </div>
            )}

            <div style={{ display: 'flex', gap: 6, marginBottom: 10 }}>
              <input
                type="text"
                className="form-input"
                placeholder="Tên bản sao cấu hình..."
                value={presetName}
                onChange={(e) => setPresetName(e.target.value)}
              />
              <button
                type="button"
                className="btn btn-sm"
                style={{ whiteSpace: 'nowrap' }}
                onClick={handleSavePreset}
              >
                Lưu bản sao
              </button>
            </div>

            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              <button type="button" className="btn btn-sm" onClick={handleLoadBaseline}>
                Khôi phục mặc định
              </button>
              <button type="button" className="btn btn-sm" onClick={handleExportConfigJson}>
                Xuất cấu hình
              </button>
              <label className="btn btn-sm" style={{ margin: 0 }}>
                Nhập cấu hình
                <input
                  type="file"
                  accept=".json"
                  style={{ display: 'none' }}
                  onChange={handleImportConfigFile}
                />
              </label>
              <button type="button" className="btn btn-sm" onClick={handleToggleJsonMode}>
                {rawJsonMode ? 'Đóng chế độ JSON' : 'Sửa JSON'}
              </button>
            </div>

            {rawJsonMode && (
              <div className="form-group" style={{ marginTop: 10 }}>
                <label className="form-label">Chỉnh sửa trực tiếp cấu hình JSON</label>
                <textarea
                  rows={10}
                  className="form-textarea mono"
                  value={rawJsonText}
                  onChange={(e) => setRawJsonText(e.target.value)}
                />
                <button
                  type="button"
                  className="btn btn-sm"
                  style={{ marginTop: 6 }}
                  onClick={handleValidateDraft}
                >
                  Kiểm tra & Áp dụng JSON
                </button>
              </div>
            )}
          </CollapsibleSection>
        </div>
      </div>

      {/* RIGHT COLUMN: Prominent Charts & 5 Concise Tabs */}
      <div>
        {/* Stale Parameter Warning Banner */}
        {isResultStale && (
          <div className="banner banner-warn">
            <div>
              <strong>Tham số đã thay đổi, cần chạy lại.</strong> Biểu đồ bên dưới đang hiển thị kết quả của lần chạy trước ({frameSummary?.mod_type}, {formatChannel(frameSummary?.channel_type)}, SNR {frameSummary?.meta.snr_nominal_db} dB).
            </div>
            <button
              type="button"
              className="btn btn-sm btn-primary"
              onClick={handleRunSingleFrame}
            >
              Chạy mô phỏng
            </button>
          </div>
        )}

        {execError && (
          <div className="banner banner-error">
            <span>{execError}</span>
          </div>
        )}

        {/* Main Card with Short Sub-Tabs & Unified Export Menu */}
        <div className="card">
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              flexWrap: 'wrap',
              gap: 10,
              marginBottom: 14,
              borderBottom: '1px solid #e2e8f0',
              paddingBottom: 10,
            }}
          >
            <div className="sub-tabs" style={{ marginBottom: 0, borderBottom: 'none', paddingBottom: 0 }}>
              <button
                type="button"
                className={`sub-tab-btn ${activeSubTab === 'abc' ? 'active' : ''}`}
                onClick={() => setActiveSubTab('abc')}
              >
                A/B/C
              </button>
              <button
                type="button"
                className={`sub-tab-btn ${activeSubTab === 'grid' ? 'active' : ''}`}
                onClick={() => setActiveSubTab('grid')}
              >
                Sóng mang
              </button>
              <button
                type="button"
                className={`sub-tab-btn ${activeSubTab === 'time' ? 'active' : ''}`}
                onClick={() => setActiveSubTab('time')}
              >
                Khung thời gian
              </button>
              <button
                type="button"
                className={`sub-tab-btn ${activeSubTab === 'channel' ? 'active' : ''}`}
                onClick={() => setActiveSubTab('channel')}
              >
                Kênh
              </button>
              <button
                type="button"
                className={`sub-tab-btn ${activeSubTab === 'snr_sweep' ? 'active' : ''}`}
                onClick={() => setActiveSubTab('snr_sweep')}
              >
                Quét SNR
              </button>
            </div>

            <ExportMenu artifacts={activeArtifacts} label="Xuất kết quả" />
          </div>

          {!frameSummary && activeSubTab !== 'snr_sweep' && (
            <div style={{ padding: '32px 16px', textAlign: 'center', color: '#475569' }}>
              <p style={{ marginBottom: 12 }}>
                Chưa có dữ liệu mô phỏng khung. Hãy bấm nút <strong>"Chạy mô phỏng"</strong> để tạo khung tín hiệu và quan sát biểu đồ.
              </p>
              <button
                type="button"
                className="btn btn-primary"
                onClick={handleRunSingleFrame}
              >
                Chạy mô phỏng
              </button>
            </div>
          )}

          {/* TAB: A/B/C (Synchronized Comparison of Branches A, B, and C) */}
          {frameSummary && activeSubTab === 'abc' && (
            <div>
              {/* Concise Data Mode & Comparison Controls */}
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 12,
                  flexWrap: 'wrap',
                  padding: '10px 14px',
                  background: '#f8fafc',
                  border: '1px solid #e2e8f0',
                  borderRadius: 8,
                  marginBottom: 14,
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  <span style={{ fontWeight: 600, fontSize: 13.5 }}>Chế độ dữ liệu:</span>
                  <button
                    type="button"
                    className={`btn btn-sm ${
                      signalDomainMode === 'normalized' ? 'btn-primary' : ''
                    }`}
                    onClick={() => setSignalDomainMode('normalized')}
                  >
                    Sau chuẩn hóa
                  </button>
                  <button
                    type="button"
                    className={`btn btn-sm ${signalDomainMode === 'raw' ? 'btn-primary' : ''}`}
                    onClick={() => setSignalDomainMode('raw')}
                  >
                    Trước chuẩn hóa
                  </button>
                  <span style={{ fontSize: 12.5, color: '#475569' }}>
                    {signalDomainMode === 'normalized'
                      ? '(Công suất trung bình mỗi nhánh bằng 1.0; chòm sao tham chiếu đã quy đổi cùng hệ số)'
                      : '(Biên độ thu thực tế sau kênh và bộ cân bằng)'}
                  </span>
                  <button
                    type="button"
                    className="help-chip"
                    title="Giải thích chế độ Trước chuẩn hóa và Sau chuẩn hóa"
                    onClick={() => onOpenGlossary('rms_normalization')}
                  >
                    ?
                  </button>
                </div>

                <div style={{ display: 'flex', alignItems: 'center', gap: 14, flexWrap: 'wrap' }}>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 13 }}>
                    <input
                      type="checkbox"
                      checked={lockAxisBounds}
                      onChange={(e) => setLockAxisBounds(e.target.checked)}
                    />
                    <span>Cùng giới hạn trục B và C</span>
                  </label>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 13 }}>
                    <input
                      type="checkbox"
                      checked={showRefConstellation}
                      onChange={(e) => setShowRefConstellation(e.target.checked)}
                    />
                    <span>Hiện chòm sao tham chiếu (B & C)</span>
                  </label>
                </div>
              </div>

              {/* Concise Summary Metrics Strip */}
              <div className="grid-4" style={{ marginBottom: 14 }}>
                <div className="kpi-box">
                  <div className="kpi-label">Điều kiện mô phỏng</div>
                  <div className="kpi-value">
                    {frameSummary.mod_type} • {frameSummary.meta.snr_nominal_db} dB
                  </div>
                  <div className="kpi-sub">
                    Kênh {formatChannel(frameSummary.channel_type)} (SNR thực đo: {frameSummary.meta.snr_measured_db.toFixed(2)} dB)
                  </div>
                </div>

                <div className="kpi-box">
                  <div className="kpi-label">Tỷ lệ lỗi bit nhánh C (BER)</div>
                  <div className="kpi-value">{frameSummary.meta.ber_C.toFixed(5)}</div>
                  <div className="kpi-sub">
                    Số bit sai: {frameSummary.branches.C.bit_errors ?? 0} / {frameSummary.branches.C.total_bits ?? 0} bit
                  </div>
                </div>

                <div className="kpi-box">
                  <div className="kpi-label">Độ lệch EVM (Nhánh B → Nhánh C)</div>
                  <div className="kpi-value">
                    {(frameSummary.meta.evm_B * 100).toFixed(1)}% → {(frameSummary.meta.evm_C * 100).toFixed(1)}%
                  </div>
                  <div className="kpi-sub">Cân bằng ZF giúp gom cụm chòm sao</div>
                </div>

                <div className="kpi-box">
                  <div className="kpi-label">Sai số ước lượng kênh LS (NMSE)</div>
                  <div className="kpi-value">
                    {frameSummary.meta.channel_nmse.toExponential(3)}
                  </div>
                  <div className="kpi-sub">Ước lượng từ ký hiệu dẫn đường BPSK</div>
                </div>
              </div>

              {/* PRIMARY CHARTS: Side-by-Side Frequency-Domain Constellations for B and C */}
              <div className="grid-2">
                {(['B', 'C'] as const).map((key) => {
                  const bInfo = frameSummary.branches[key];
                  const sig =
                    signalDomainMode === 'raw' && bInfo.raw
                      ? bInfo.raw
                      : bInfo.normalized;
                  const refConst =
                    signalDomainMode === 'normalized' &&
                    bInfo.reference_in_normalized_coords
                      ? bInfo.reference_in_normalized_coords
                      : frameSummary.branches.reference_constellation_unit;

                  const color = key === 'B' ? '#ea580c' : '#7c3aed';
                  const pillClass = key === 'B' ? 'branch-pill-B' : 'branch-pill-C';
                  const cardClass = key === 'B' ? 'branch-card-B' : 'branch-card-C';

                  const traces: any[] = [];
                  if (showRefConstellation && refConst) {
                    traces.push({
                      x: refConst.i,
                      y: refConst.q,
                      type: 'scatter',
                      mode: 'markers',
                      name: 'Chòm sao tham chiếu',
                      marker: {
                        color: '#64748b',
                        size: 8,
                        symbol: 'cross-thin',
                        line: { width: 1.5, color: '#475569' },
                      },
                    });
                  }
                  traces.push({
                    x: sig.i,
                    y: sig.q,
                    type: 'scatter',
                    mode: 'markers',
                    name: `Nhánh ${key}`,
                    marker: { color, size: 6.5, opacity: 0.85 },
                  });

                  const activePower =
                    signalDomainMode === 'raw'
                      ? bInfo.power_before_norm
                      : bInfo.power_after_norm;

                  return (
                    <div key={key} className={`card ${cardClass}`} style={{ marginTop: 0 }}>
                      <div
                        style={{
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'space-between',
                          marginBottom: 8,
                          flexWrap: 'wrap',
                          gap: 6,
                        }}
                      >
                        <span className={pillClass}>
                          {key === 'B'
                            ? 'Nhánh B — Sau FFT, trước cân bằng (Miền tần số)'
                            : 'Nhánh C — Sau ước lượng LS & cân bằng ZF (Miền tần số)'}
                        </span>
                        <span className="mono" style={{ fontSize: 12, color: '#475569' }}>
                          Công suất: {activePower.toFixed(3)}
                        </span>
                      </div>

                      <PlotView
                        title={
                          key === 'B'
                            ? 'Chòm sao thu trước cân bằng Y[m, k] (Tỷ lệ 1:1)'
                            : 'Chòm sao sau cân bằng ZF X̂[m, k] (Tỷ lệ 1:1)'
                        }
                        subtitle={
                          key === 'B'
                            ? `128 điểm sóng mang dữ liệu • EVM: ${(frameSummary.meta.evm_B * 100).toFixed(1)}%`
                            : `128 điểm sóng mang dữ liệu • EVM: ${(frameSummary.meta.evm_C * 100).toFixed(1)}% • BER: ${frameSummary.meta.ber_C.toFixed(4)}`
                        }
                        height={350}
                        equalAspect={true}
                        fixedRange={sharedBCConstellationRange}
                        exportFilename={`constellation_branch_${key}_frame_${frameSummary.frame_id}`}
                        data={traces}
                        layout={{
                          xaxis: { title: 'Thành phần đồng pha (I)' },
                          yaxis: { title: 'Thành phần vuông pha (Q)' },
                        }}
                      />
                    </div>
                  );
                })}
              </div>

              {/* BRANCH A: Time-Domain Payload Waveform (After CP Removal, Before FFT) */}
              <div className="card branch-card-A" style={{ marginTop: 14 }}>
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    marginBottom: 8,
                    flexWrap: 'wrap',
                    gap: 8,
                  }}
                >
                  <div>
                    <span className="branch-pill-A">
                      Nhánh A — Miền thời gian sau bỏ CP, trước FFT
                    </span>
                    <span style={{ fontSize: 12.5, color: '#475569', marginLeft: 10 }}>
                      Tín hiệu dữ liệu thu ở miền thời gian (đã chịu kênh & nhiễu, không phải chòm sao QAM)
                    </span>
                  </div>
                  <span className="mono" style={{ fontSize: 12, color: '#475569' }}>
                    Công suất:{' '}
                    {(signalDomainMode === 'raw'
                      ? frameSummary.branches.A.power_before_norm
                      : frameSummary.branches.A.power_after_norm
                    ).toFixed(3)}
                  </span>
                </div>

                {(() => {
                  const sigA =
                    signalDomainMode === 'raw' && frameSummary.branches.A.raw
                      ? frameSummary.branches.A.raw
                      : frameSummary.branches.A.normalized;
                  const sampleIdx = Array.from({ length: sigA.length }, (_, i) => i);
                  return (
                    <PlotView
                      title={`Dạng sóng miền thời gian Nhánh A (${
                        signalDomainMode === 'raw' ? 'Trước chuẩn hóa' : 'Sau chuẩn hóa'
                      }, L = ${sigA.length} mẫu)`}
                      subtitle="Hai ký hiệu dữ liệu nối tiếp ở miền thời gian sau khi cắt bỏ CP"
                      height={270}
                      exportFilename={`waveform_branch_A_frame_${frameSummary.frame_id}`}
                      data={[
                        {
                          x: sampleIdx,
                          y: sigA.i,
                          type: 'scatter',
                          mode: 'lines',
                          name: 'Thành phần I[n]',
                          line: { color: '#2563eb', width: 1.8 },
                        },
                        {
                          x: sampleIdx,
                          y: sigA.q,
                          type: 'scatter',
                          mode: 'lines',
                          name: 'Thành phần Q[n]',
                          line: { color: '#0284c7', width: 1.4, dash: 'dot' },
                        },
                      ]}
                      layout={{
                        xaxis: { title: 'Chỉ số mẫu thời gian cửa sổ dữ liệu n (0..127)' },
                        yaxis: { title: 'Biên độ mẫu thời gian' },
                      }}
                    />
                  );
                })()}
              </div>
            </div>
          )}

          {/* TAB: SUBCARRIER GRID ("Sóng mang") */}
          {frameSummary && activeSubTab === 'grid' && (
            <div>
              <div style={{ marginBottom: 12, fontSize: 13.5, color: '#334155' }}>
                Lưới tần số gồm <strong>{frameSummary.subcarrier_grid.nfft} sóng mang con</strong> (cột k = 0..{frameSummary.subcarrier_grid.nfft - 1}). Hàng đầu là ký hiệu dẫn đường BPSK (±1), theo sau là {frameSummary.subcarrier_grid.num_payload_symbols} ký hiệu dữ liệu ({frameSummary.mod_type}). Nhấp vào một ô để xem giá trị phát và thu tại sóng mang đó.
              </div>

              {/* Horizontal Transposed Grid within its own scroll container */}
              <div
                style={{
                  overflowX: 'auto',
                  border: '1px solid #e2e8f0',
                  borderRadius: 8,
                  padding: 12,
                  marginBottom: 14,
                }}
              >
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6, minWidth: 920 }}>
                  {/* Preamble Row */}
                  <div
                    style={{
                      display: 'grid',
                      gridTemplateColumns: `150px repeat(${frameSummary.subcarrier_grid.nfft}, minmax(12px, 1fr))`,
                      gap: 2,
                      alignItems: 'center',
                    }}
                  >
                    <div style={{ fontSize: 12, fontWeight: 700, color: '#1e293b' }}>
                      Dẫn đường (BPSK)
                    </div>
                    {frameSummary.subcarrier_grid.rows.map((row) => (
                      <div
                        key={`pre_${row.k}`}
                        title={`Sóng mang k=${row.k}: BPSK = ${row.preamble_bpsk >= 0 ? '+1' : '-1'}`}
                        style={{
                          height: 22,
                          borderRadius: 2,
                          background: row.preamble_bpsk >= 0 ? '#1d4ed8' : '#93c5fd',
                        }}
                      />
                    ))}
                  </div>

                  {/* Payload Symbol Rows */}
                  {Array.from(
                    { length: frameSummary.subcarrier_grid.num_payload_symbols },
                    (_, mIdx) => (
                      <div
                        key={`pay_row_${mIdx}`}
                        style={{
                          display: 'grid',
                          gridTemplateColumns: `150px repeat(${frameSummary.subcarrier_grid.nfft}, minmax(12px, 1fr))`,
                          gap: 2,
                          alignItems: 'center',
                        }}
                      >
                        <div style={{ fontSize: 12, fontWeight: 700, color: '#1e293b' }}>
                          Ký hiệu dữ liệu {mIdx + 1}
                        </div>
                        {frameSummary.subcarrier_grid.rows.map((row) => {
                          const cell = row.columns[mIdx];
                          const isSelected =
                            selectedCell?.k === row.k && selectedCell?.cell.m === mIdx;
                          const hasErr = cell.bit_errors > 0;
                          const bg = hasErr
                            ? '#dc2626'
                            : `rgba(124, 58, 237, ${Math.min(1, Math.max(0.25, cell.tx_mag / 1.4))})`;
                          return (
                            <button
                              key={`cell_${mIdx}_${row.k}`}
                              type="button"
                              title={`Sóng mang k=${row.k}, Ký hiệu dữ liệu ${mIdx + 1}: Bit phát [${cell.tx_bits}] → Bit thu [${cell.rx_bits_c}]`}
                              onClick={() =>
                                setSelectedCell({
                                  k: row.k,
                                  preambleBpsk: row.preamble_bpsk,
                                  cell,
                                })
                              }
                              style={{
                                height: 24,
                                padding: 0,
                                border: isSelected
                                  ? '2px solid #0f172a'
                                  : '1px solid rgba(255,255,255,0.6)',
                                borderRadius: 2,
                                background: bg,
                                cursor: 'pointer',
                              }}
                            />
                          );
                        })}
                      </div>
                    )
                  )}
                </div>
                <div style={{ fontSize: 12, color: '#64748b', marginTop: 8 }}>
                  Chú giải màu: Xanh dương = Ký hiệu dẫn đường BPSK (±1) • Tím = Sóng mang dữ liệu thu đúng bit • Đỏ = Sóng mang có bit giải điều chế bị lỗi.
                </div>
              </div>

              {selectedCell && (
                <div className="kpi-box" style={{ marginBottom: 14 }}>
                  <div className="kpi-label">
                    <span>
                      Chi tiết Sóng mang k = {selectedCell.k}, Ký hiệu dữ liệu {selectedCell.cell.m + 1}
                    </span>
                  </div>
                  <div className="grid-4" style={{ marginTop: 8, fontSize: 13 }}>
                    <div>
                      <div style={{ color: '#64748b', fontSize: 12 }}>Điểm phát X[m, k]</div>
                      <div className="mono" style={{ fontWeight: 700 }}>
                        {selectedCell.cell.tx_i.toFixed(3)} {selectedCell.cell.tx_q >= 0 ? '+' : ''}
                        {selectedCell.cell.tx_q.toFixed(3)}j
                      </div>
                    </div>
                    <div>
                      <div style={{ color: '#64748b', fontSize: 12 }}>Trước cân bằng Y[m, k] (B)</div>
                      <div className="mono" style={{ fontWeight: 700 }}>
                        {selectedCell.cell.rx_b_i.toFixed(3)} {selectedCell.cell.rx_b_q >= 0 ? '+' : ''}
                        {selectedCell.cell.rx_b_q.toFixed(3)}j
                      </div>
                    </div>
                    <div>
                      <div style={{ color: '#64748b', fontSize: 12 }}>Sau cân bằng X̂[m, k] (C)</div>
                      <div className="mono" style={{ fontWeight: 700 }}>
                        {selectedCell.cell.rx_c_i.toFixed(3)} {selectedCell.cell.rx_c_q >= 0 ? '+' : ''}
                        {selectedCell.cell.rx_c_q.toFixed(3)}j
                      </div>
                    </div>
                    <div>
                      <div style={{ color: '#64748b', fontSize: 12 }}>Bit phát → Bit thu (C)</div>
                      <div className="mono" style={{ fontWeight: 700 }}>
                        {selectedCell.cell.tx_bits} → {selectedCell.cell.rx_bits_c} ({selectedCell.cell.bit_errors} lỗi)
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {/* Primary Plot: Subcarrier Magnitude Comparison */}
              <div style={{ marginBottom: 8, display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <div style={{ fontWeight: 600, fontSize: 13.5 }}>
                  So sánh biên độ sóng mang trên Ký hiệu dữ liệu {selectedSymbolCol + 1}
                </div>
                <div style={{ display: 'flex', gap: 6 }}>
                  {Array.from(
                    { length: frameSummary.subcarrier_grid.num_payload_symbols },
                    (_, idx) => (
                      <button
                        key={idx}
                        type="button"
                        className={`btn btn-sm ${selectedSymbolCol === idx ? 'btn-primary' : ''}`}
                        onClick={() => setSelectedSymbolCol(idx)}
                      >
                        Ký hiệu dữ liệu {idx + 1}
                      </button>
                    )
                  )}
                </div>
              </div>

              <PlotView
                title={`Biên độ trên 64 sóng mang con — Ký hiệu dữ liệu ${selectedSymbolCol + 1}`}
                subtitle="Đối chiếu biên độ phát |X[k]|, trước cân bằng |Y[k]| (Nhánh B) và sau cân bằng |X̂[k]| (Nhánh C)"
                height={310}
                exportFilename={`subcarrier_mag_sym_${selectedSymbolCol + 1}`}
                data={[
                  {
                    x: frameSummary.subcarrier_grid.rows.map((r) => r.k),
                    y: frameSummary.subcarrier_grid.rows.map(
                      (r) => r.columns[selectedSymbolCol]?.tx_mag ?? 0
                    ),
                    type: 'scatter',
                    mode: 'lines+markers',
                    name: '|X[k]| (Phát)',
                    marker: { size: 5 },
                    line: { color: '#1e293b', width: 1.8 },
                  },
                  {
                    x: frameSummary.subcarrier_grid.rows.map((r) => r.k),
                    y: frameSummary.subcarrier_grid.rows.map((r) => {
                      const c = r.columns[selectedSymbolCol];
                      return c ? Math.hypot(c.rx_b_i, c.rx_b_q) : 0;
                    }),
                    type: 'scatter',
                    mode: 'lines',
                    name: '|Y[k]| (Nhánh B - Trước cân bằng)',
                    line: { color: '#ea580c', width: 1.5, dash: 'dot' },
                  },
                  {
                    x: frameSummary.subcarrier_grid.rows.map((r) => r.k),
                    y: frameSummary.subcarrier_grid.rows.map((r) => {
                      const c = r.columns[selectedSymbolCol];
                      return c ? Math.hypot(c.rx_c_i, c.rx_c_q) : 0;
                    }),
                    type: 'scatter',
                    mode: 'lines+markers',
                    name: '|X̂[k]| (Nhánh C - Sau cân bằng)',
                    marker: { size: 4 },
                    line: { color: '#7c3aed', width: 1.6 },
                  },
                ]}
                layout={{
                  xaxis: { title: 'Chỉ số sóng mang con k (0..63)' },
                  yaxis: { title: 'Biên độ' },
                }}
              />

              <CollapsibleSection
                title="Bảng số liệu toàn bộ sóng mang"
                subtitle="Giá trị phức phát/thu và chuỗi bit trên từng sóng mang k"
              >
                <div className="table-wrap" style={{ maxHeight: 320, overflowY: 'auto' }}>
                  <table className="data-table mono">
                    <thead>
                      <tr>
                        <th>Sóng mang k</th>
                        <th>Dẫn đường BPSK</th>
                        <th>Phát X[m,k]</th>
                        <th>Thu Nhánh B Y[m,k]</th>
                        <th>Thu Nhánh C X̂[m,k]</th>
                        <th>Bit phát → Bit thu</th>
                      </tr>
                    </thead>
                    <tbody>
                      {frameSummary.subcarrier_grid.rows.map((row) => {
                        const c = row.columns[selectedSymbolCol] || row.columns[0];
                        return (
                          <tr key={row.k}>
                            <td>k = {row.k}</td>
                            <td>{row.preamble_bpsk >= 0 ? '+1' : '-1'}</td>
                            <td>
                              {c.tx_i.toFixed(3)} {c.tx_q >= 0 ? '+' : ''}
                              {c.tx_q.toFixed(3)}j
                            </td>
                            <td>
                              {c.rx_b_i.toFixed(3)} {c.rx_b_q >= 0 ? '+' : ''}
                              {c.rx_b_q.toFixed(3)}j
                            </td>
                            <td>
                              {c.rx_c_i.toFixed(3)} {c.rx_c_q >= 0 ? '+' : ''}
                              {c.rx_c_q.toFixed(3)}j
                            </td>
                            <td>
                              {c.tx_bits} → {c.rx_bits_c} ({c.bit_errors} lỗi)
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </CollapsibleSection>
            </div>
          )}

          {/* TAB: TIME DOMAIN ("Khung thời gian") */}
          {frameSummary && activeSubTab === 'time' && (
            <div>
              <PlotView
                title={`Dạng sóng toàn khung miền thời gian (${frameSummary.time_domain.total_tx_samples} mẫu)`}
                subtitle="Gồm 1 ký hiệu dẫn đường và các ký hiệu dữ liệu; mỗi ký hiệu gồm vùng CP ở đầu và thân IFFT ở sau"
                height={310}
                exportFilename={`time_frame_${frameSummary.frame_id}`}
                data={[
                  {
                    x: frameSummary.time_domain.tx_signal.i.map((_, i) => i),
                    y: frameSummary.time_domain.tx_signal.i,
                    type: 'scatter',
                    mode: 'lines',
                    name: 'Phần thực phát Re{x_tx[n]}',
                    line: { color: '#2563eb', width: 1.5 },
                  },
                  {
                    x: frameSummary.time_domain.rx_signal.mag.map((_, i) => i),
                    y: frameSummary.time_domain.rx_signal.mag,
                    type: 'scatter',
                    mode: 'lines',
                    name: 'Biên độ thu |y_rx[n]| (sau kênh)',
                    line: { color: '#ea580c', width: 1.3 },
                  },
                ]}
                layout={{
                  xaxis: { title: 'Chỉ số mẫu thời gian n trong khung' },
                  yaxis: { title: 'Biên độ' },
                }}
              />

              {/* Per-Symbol CP Copy Verification */}
              <div style={{ marginTop: 16 }}>
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    marginBottom: 10,
                    flexWrap: 'wrap',
                    gap: 8,
                  }}
                >
                  <div style={{ fontWeight: 700, fontSize: 14 }}>
                    Kiểm tra sao chép Tiền tố vòng (CP) trên từng ký hiệu OFDM
                  </div>
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                    {frameSummary.time_domain.symbols.map((_, idx) => (
                      <button
                        key={idx}
                        type="button"
                        className={`btn btn-sm ${selectedSymbolIdx === idx ? 'btn-primary' : ''}`}
                        onClick={() => setSelectedSymbolIdx(idx)}
                      >
                        {idx === 0 ? 'Ký hiệu dẫn đường' : `Ký hiệu dữ liệu ${idx}`}
                      </button>
                    ))}
                  </div>
                </div>

                {(() => {
                  const sym =
                    frameSummary.time_domain.symbols[selectedSymbolIdx] ||
                    frameSummary.time_domain.symbols[0];
                  const cpLen = sym.cp_length;
                  const nfft = sym.nfft;
                  const cpIdx = Array.from({ length: cpLen }, (_, i) => i);
                  return (
                    <PlotView
                      title={`Đối chiếu ${cpLen} mẫu CP đầu [0..${cpLen - 1}] và ${cpLen} mẫu cuối thân IFFT [${nfft}..${nfft + cpLen - 1}]`}
                      subtitle="Hai đường trùng khít chứng minh vùng CP ở đầu ký hiệu là bản sao chính xác từ phần đuôi của ký hiệu đó"
                      height={270}
                      exportFilename={`cp_check_sym_${selectedSymbolIdx}`}
                      data={[
                        {
                          x: cpIdx,
                          y: cpIdx.map((i) => sym.with_cp.i[i]),
                          type: 'scatter',
                          mode: 'lines+markers',
                          name: `Vùng CP đầu [0..${cpLen - 1}]`,
                          marker: { size: 7, symbol: 'circle' },
                          line: { color: '#ea580c', width: 2 },
                        },
                        {
                          x: cpIdx,
                          y: cpIdx.map((i) => sym.with_cp.i[nfft + i]),
                          type: 'scatter',
                          mode: 'lines+markers',
                          name: `Phần đuôi gốc [${nfft}..${nfft + cpLen - 1}]`,
                          marker: { size: 6, symbol: 'x' },
                          line: { color: '#2563eb', width: 1.6, dash: 'dash' },
                        },
                      ]}
                      layout={{
                        xaxis: { title: `Vị trí mẫu trong vùng CP (0..${cpLen - 1})` },
                        yaxis: { title: 'Biên độ phần thực Re{x}' },
                      }}
                    />
                  );
                })()}
              </div>
            </div>
          )}

          {/* TAB: CHANNEL ("Kênh") */}
          {frameSummary && activeSubTab === 'channel' && (
            <div>
              <div className="grid-3" style={{ marginBottom: 14 }}>
                <div className="kpi-box">
                  <div className="kpi-label">Mô hình kênh truyền</div>
                  <div className="kpi-value">
                    {formatChannel(frameSummary.channel.channel_type)} ({frameSummary.channel.num_taps} tap)
                  </div>
                  <div className="kpi-sub">
                    Công suất kênh tức thời: {frameSummary.channel.instantaneous_power.toFixed(4)}
                  </div>
                </div>

                <div className="kpi-box">
                  <div className="kpi-label">SNR danh định / SNR thực đo</div>
                  <div className="kpi-value">
                    {frameSummary.channel.snr_nominal_db} dB / {frameSummary.channel.snr_measured_db.toFixed(2)} dB
                  </div>
                  <div className="kpi-sub">
                    Phương sai nhiễu: {frameSummary.channel.noise_variance.toExponential(3)}
                  </div>
                </div>

                <div className="kpi-box">
                  <div className="kpi-label">Sai số ước lượng kênh LS (NMSE)</div>
                  <div className="kpi-value">
                    {frameSummary.channel.nmse.toExponential(3)}
                  </div>
                  <div className="kpi-sub">
                    So sánh ước lượng LS với đáp ứng kênh thực
                  </div>
                </div>
              </div>

              <div className="grid-2">
                <PlotView
                  title="Đáp ứng tần số kênh thực |H_true[k]| và ước lượng LS |Ĥ_LS[k]| (dB)"
                  subtitle="Ước lượng kênh LS được tính từ ký hiệu dẫn đường BPSK trên 64 sóng mang"
                  height={320}
                  exportFilename={`channel_freq_response_frame_${frameSummary.frame_id}`}
                  data={[
                    {
                      x: frameSummary.channel.h_true.mag_db.map((_, k) => k),
                      y: frameSummary.channel.h_true.mag_db,
                      type: 'scatter',
                      mode: 'lines',
                      name: '|H_true[k]| (Kênh thực)',
                      line: { color: '#1e293b', width: 2.2 },
                    },
                    {
                      x: frameSummary.channel.h_hat.mag_db.map((_, k) => k),
                      y: frameSummary.channel.h_hat.mag_db,
                      type: 'scatter',
                      mode: 'lines+markers',
                      name: '|Ĥ_LS[k]| (Ước lượng LS)',
                      marker: { size: 5, color: '#7c3aed' },
                      line: { color: '#7c3aed', width: 1.5, dash: 'dot' },
                    },
                  ]}
                  layout={{
                    xaxis: { title: 'Chỉ số sóng mang con k (0..63)' },
                    yaxis: { title: 'Biên độ (dB)' },
                  }}
                />

                <PlotView
                  title={`Đáp ứng xung miền thời gian |h[l]| (${frameSummary.channel.num_taps} đường truyền)`}
                  subtitle="So sánh công suất từng đường truyền |h[l]|² với mức kỳ vọng trung bình"
                  height={320}
                  exportFilename={`channel_taps_frame_${frameSummary.frame_id}`}
                  data={[
                    {
                      x: frameSummary.channel.taps.map((t) => t.tap_index),
                      y: frameSummary.channel.taps.map((t) => t.magnitude),
                      type: 'bar',
                      name: 'Biên độ |h[l]|',
                      marker: { color: '#2563eb' },
                    },
                    {
                      x: frameSummary.channel.taps.map((t) => t.tap_index),
                      y: frameSummary.channel.taps.map((t) => t.power),
                      type: 'scatter',
                      mode: 'lines+markers',
                      name: 'Công suất |h[l]|²',
                      line: { color: '#ea580c', width: 2 },
                    },
                    {
                      x: frameSummary.channel.taps.map((t) => t.tap_index),
                      y: frameSummary.channel.taps.map((t) => t.expected_pdp_power),
                      type: 'scatter',
                      mode: 'lines',
                      name: 'Công suất kỳ vọng PDP đều',
                      line: { color: '#64748b', dash: 'dash' },
                    },
                  ]}
                  layout={{
                    xaxis: { title: 'Chỉ số trễ đường truyền l (mẫu)' },
                    yaxis: { title: 'Biên độ / Công suất' },
                  }}
                />
              </div>

              <CollapsibleSection
                title="Đáp ứng pha & Bảng hệ số đường truyền"
                subtitle="So sánh góc pha trên 64 sóng mang và giá trị phức của từng tap kênh"
              >
                <PlotView
                  title="Đáp ứng pha ∠H_true[k] và ∠Ĥ_LS[k] (độ)"
                  height={250}
                  exportFilename={`channel_phase_frame_${frameSummary.frame_id}`}
                  data={[
                    {
                      x: frameSummary.channel.h_true.phase_deg.map((_, k) => k),
                      y: frameSummary.channel.h_true.phase_deg,
                      type: 'scatter',
                      mode: 'lines+markers',
                      name: '∠H_true[k] (Kênh thực)',
                      marker: { size: 4 },
                      line: { color: '#2563eb', width: 1.8 },
                    },
                    {
                      x: frameSummary.channel.h_hat.phase_deg.map((_, k) => k),
                      y: frameSummary.channel.h_hat.phase_deg,
                      type: 'scatter',
                      mode: 'lines+markers',
                      name: '∠Ĥ_LS[k] (Ước lượng LS)',
                      marker: { size: 5, symbol: 'x' },
                      line: { color: '#ea580c', width: 1.4, dash: 'dot' },
                    },
                  ]}
                  layout={{
                    xaxis: { title: 'Chỉ số sóng mang con k (0..63)' },
                    yaxis: { title: 'Pha (độ)' },
                  }}
                />
              </CollapsibleSection>
            </div>
          )}

          {/* TAB: SNR SWEEP ("Quét SNR") */}
          {activeSubTab === 'snr_sweep' && (
            <div>
              <div
                style={{
                  background: '#f8fafc',
                  border: '1px solid #e2e8f0',
                  borderRadius: 8,
                  padding: 12,
                  marginBottom: 14,
                }}
              >
                <div className="grid-4" style={{ alignItems: 'end' }}>
                  <div className="form-group" style={{ marginBottom: 0 }}>
                    <label className="form-label">Mô hình kênh</label>
                    <select
                      className="form-select"
                      value={sweepChannel}
                      onChange={(e) => setSweepChannel(e.target.value)}
                    >
                      {draftConfig.channel_types.map((ch) => (
                        <option key={ch} value={ch}>
                          {formatChannel(ch)}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="form-group" style={{ marginBottom: 0 }}>
                    <label className="form-label">Số khung / mức SNR</label>
                    <input
                      type="number"
                      min="1"
                      max="200"
                      className="form-input mono"
                      value={sweepFramesPerPoint}
                      onChange={(e) => setSweepFramesPerPoint(Number(e.target.value))}
                    />
                  </div>

                  <div className="form-group" style={{ marginBottom: 0 }}>
                    <label className="form-label">Dải SNR (dB)</label>
                    <input
                      type="text"
                      className="form-input mono"
                      value={sweepSnrText}
                      onChange={(e) => setSweepSnrText(e.target.value)}
                    />
                  </div>

                  <div>
                    <button
                      type="button"
                      className="btn btn-primary"
                      style={{ width: '100%' }}
                      disabled={busyJob !== null}
                      onClick={handleRunSnrSweep}
                    >
                      {busyJob === 'snr_sweep' ? 'Đang chạy quét SNR...' : 'Chạy quét SNR'}
                    </button>
                  </div>
                </div>
              </div>

              {!latestSnrSweepRun ? (
                <div style={{ padding: '28px 12px', textAlign: 'center', color: '#64748b' }}>
                  Chưa có kết quả quét SNR. Hãy bấm <strong>"Chạy quét SNR"</strong> để vẽ đường cong BER, EVM và NMSE theo SNR.
                </div>
              ) : (
                <div>
                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      marginBottom: 10,
                      flexWrap: 'wrap',
                      gap: 8,
                    }}
                  >
                    <div style={{ fontSize: 13.5, color: '#334155' }}>
                      Kênh: <strong>{formatChannel(latestSnrSweepRun.summary.channel_type)}</strong> • Số khung mỗi mức SNR:{' '}
                      <strong className="mono">{latestSnrSweepRun.summary.num_frames_per_point}</strong>
                    </div>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 13 }}>
                      <input
                        type="checkbox"
                        checked={useLogScaleBer}
                        onChange={(e) => setUseLogScaleBer(e.target.checked)}
                      />
                      <span>Dùng trục logarit cho BER & NMSE</span>
                    </label>
                  </div>

                  {(() => {
                    const curvesByMod: Record<string, any[]> =
                      latestSnrSweepRun.summary.curves_by_modulation || {};
                    const zeroBerNotes: string[] = [];
                    Object.entries(curvesByMod).forEach(([mod, pts]) => {
                      const zeroSnrs = pts
                        .filter((p) => Number(p.ber_c) === 0)
                        .map((p) => `${p.snr_nominal_db} dB`);
                      if (zeroSnrs.length > 0) {
                        zeroBerNotes.push(`${mod} (${zeroSnrs.join(', ')})`);
                      }
                    });

                    return (
                      <>
                        {useLogScaleBer && zeroBerNotes.length > 0 && (
                          <div className="banner banner-info">
                            <div>
                              <strong>Ghi chú hiển thị trục logarit:</strong> Các điểm đo có{' '}
                              <strong>BER = 0 (0 lỗi bit)</strong> tại {zeroBerNotes.join('; ')} không thể vẽ trên trục logarit và không bị thay bằng số dương giả. Bỏ chọn "Dùng trục logarit" hoặc mở bảng số liệu bên dưới để xem đầy đủ các điểm BER = 0.
                            </div>
                          </div>
                        )}

                        <div className="grid-2">
                          <PlotView
                            title="Tỷ lệ lỗi bit nhánh C (BER) theo SNR (dB)"
                            subtitle="So sánh độ nhạy nhiễu của bộ thu vật lý giữa QPSK, 16QAM và 64QAM"
                            height={330}
                            exportFilename={`snr_sweep_ber_${latestSnrSweepRun.run_id}`}
                            data={Object.entries(curvesByMod).map(([mod, pts]) => {
                              const filteredPts = useLogScaleBer
                                ? pts.filter((p: any) => Number(p.ber_c) > 0)
                                : pts;
                              return {
                                x: filteredPts.map((p: any) => p.snr_nominal_db),
                                y: filteredPts.map((p: any) => p.ber_c),
                                type: 'scatter',
                                mode: 'lines+markers',
                                name: `${mod}`,
                              };
                            })}
                            layout={{
                              xaxis: { title: 'SNR danh định (dB)' },
                              yaxis: {
                                title: 'Tỷ lệ lỗi bit (BER)',
                                type: useLogScaleBer ? 'log' : 'linear',
                              },
                            }}
                          />

                          <PlotView
                            title="Sai số ước lượng kênh LS (NMSE) & EVM theo SNR (dB)"
                            subtitle="Đánh giá chất lượng ước lượng kênh từ ký hiệu dẫn đường và độ lệch chòm sao sau cân bằng"
                            height={330}
                            exportFilename={`snr_sweep_nmse_${latestSnrSweepRun.run_id}`}
                            data={[
                              {
                                x: (latestSnrSweepRun.summary.nmse_curve || []).map(
                                  (p: any) => p.snr_nominal_db
                                ),
                                y: (latestSnrSweepRun.summary.nmse_curve || []).map(
                                  (p: any) => p.channel_nmse_mean
                                ),
                                type: 'scatter',
                                mode: 'lines+markers',
                                name: 'NMSE ước lượng kênh LS',
                                line: { color: '#0d9488', width: 2 },
                              },
                              ...Object.entries(curvesByMod).map(([mod, pts]) => ({
                                x: pts.map((p: any) => p.snr_nominal_db),
                                y: pts.map((p: any) => p.evm_c_mean),
                                type: 'scatter',
                                mode: 'lines+markers',
                                name: `EVM Nhánh C (${mod})`,
                                line: { dash: 'dot' },
                              })),
                            ]}
                            layout={{
                              xaxis: { title: 'SNR danh định (dB)' },
                              yaxis: {
                                title: 'NMSE / EVM',
                                type: useLogScaleBer ? 'log' : 'linear',
                              },
                            }}
                          />
                        </div>

                        <CollapsibleSection
                          title="Bảng số liệu chi tiết theo từng mức SNR"
                          subtitle="Bao gồm cả các điểm đạt 0 lỗi bit (BER = 0.00000)"
                        >
                          <div className="table-wrap">
                            <table className="data-table mono">
                              <thead>
                                <tr>
                                  <th>Điều chế</th>
                                  <th>SNR (dB)</th>
                                  <th>Số bit lỗi / Tổng bit</th>
                                  <th>BER (Nhánh C)</th>
                                  <th>EVM Nhánh B</th>
                                  <th>EVM Nhánh C</th>
                                  <th>NMSE Kênh</th>
                                </tr>
                              </thead>
                              <tbody>
                                {(latestSnrSweepRun.summary.table_rows || []).map(
                                  (row: any, i: number) => (
                                    <tr key={i}>
                                      <td style={{ fontWeight: 700 }}>{row.modulation}</td>
                                      <td>{row.snr_nominal_db} dB</td>
                                      <td>
                                        {row.total_bit_errors} / {row.total_bits_compared}
                                      </td>
                                      <td>{Number(row.ber_c).toFixed(5)}</td>
                                      <td>{(Number(row.evm_b_mean) * 100).toFixed(2)}%</td>
                                      <td>{(Number(row.evm_c_mean) * 100).toFixed(2)}%</td>
                                      <td>{Number(row.channel_nmse_mean).toExponential(3)}</td>
                                    </tr>
                                  )
                                )}
                              </tbody>
                            </table>
                          </div>
                        </CollapsibleSection>
                      </>
                    );
                  })()}
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
