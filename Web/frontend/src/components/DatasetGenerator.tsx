import { useEffect, useId, useMemo, useState } from 'react';
import { apiClient } from '../api/client';
import type { DatasetEstimate, OFDMConfigData, RunRecord } from '../types/api';
import { formatChannel } from '../utils/labels';

export const SCENARIOS = ['TH1', 'TH2', 'TH5'] as const;
export type Scenario = typeof SCENARIOS[number];
const SCENARIO_NAMES: Record<Scenario, string> = {
  TH1: 'Cơ sở', TH2: 'Cửa sổ dài hơn', TH5: 'Kênh Rayleigh có ISI',
};
type Preset = Scenario | 'active' | 'custom';
type DatasetDraft = {
  config: OFDMConfigData; name: string; frames: number;
  snrMode: 'demo' | 'full' | 'custom'; snr: string; channels: string[];
};

function makeDraft(preset: Preset, base: OFDMConfigData): DatasetDraft {
  const scenario = preset === 'TH1' || preset === 'TH2' || preset === 'TH5';
  const config = scenario ? {
    ...base, nfft: 64, cp_length: preset === 'TH5' ? 4 : 16,
    num_payload_symbols: preset === 'TH1' ? 2 : 4, num_taps: 8,
    allow_isi: preset === 'TH5', seed: { TH1: 3101, TH2: 3102, TH5: 3105 }[preset],
    snr_db_range: Array.from({ length: 16 }, (_, index) => -10 + 2 * index),
    channel_types: preset === 'TH5' ? ['rayleigh'] : ['awgn', 'rayleigh'],
  } : base;
  return { config, name: scenario ? preset : 'ofdm_amr_dataset', frames: scenario ? 100 : 10,
    snrMode: scenario ? 'full' : 'demo', snr: '0, 5, 10, 15, 20', channels: config.channel_types };
}

function generationPayload(draft: DatasetDraft) {
  return {
    config: {
      ...draft.config, channel_types: draft.channels,
      payload_window_length: draft.config.nfft * draft.config.num_payload_symbols,
    },
    dataset_name: draft.name.trim() || 'ofdm_dataset',
    num_frames_per_condition: draft.frames, snr_mode: draft.snrMode,
    custom_snr_list: draft.snrMode === 'custom'
      ? draft.snr.split(',').filter((value) => value.trim()).map(Number)
      : null,
    channel_types: draft.channels,
  };
}

interface DatasetGeneratorProps {
  activeConfig: OFDMConfigData;
  scenarioOnly?: boolean;
  onDatasetsChanged: () => Promise<void>;
  onCreated?: (run: RunRecord, scenario?: Scenario) => void;
}

export function DatasetGenerator({
  activeConfig, scenarioOnly = false, onDatasetsChanged, onCreated,
}: DatasetGeneratorProps) {
  const fieldsId = useId();
  const [busy, setBusy] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  // Generator Form
  const [preset, setPreset] = useState<Preset>(scenarioOnly ? 'TH1' : 'active');
  const [drafts, setDrafts] = useState<Partial<Record<Preset, DatasetDraft>>>({});
  const draft = useMemo(() => {
    const value = drafts[preset] || makeDraft(preset, activeConfig);
    return preset === 'active' ? { ...value, config: activeConfig } : value;
  }, [preset, drafts, activeConfig]);
  const { name: datasetName, snrMode, snr: customSnrStr, frames: framesPerCondition, channels: selectedChannels } = draft;
  const selectedScenario = SCENARIOS.find((name) => name === preset);
  const updateDraft = (patch: Partial<DatasetDraft>) => setDrafts((prev) => ({
    ...prev, [preset]: { ...draft, ...patch },
  }));
  const payload = useMemo(() => generationPayload(draft), [draft]);

  // Live Estimate
  const [estimate, setEstimate] = useState<DatasetEstimate | null>(null);
  const [estimateError, setEstimateError] = useState<string | null>(null);

  // Recompute dataset estimate whenever generator parameters change
  useEffect(() => {
    let current = true;
    setEstimate(null);
    setEstimateError(null);
    if (!payload.channel_types.length || payload.custom_snr_list?.some((value) => !Number.isFinite(value))) {
      setEstimateError('Hãy chọn kênh và nhập các mức SNR hợp lệ.');
      return;
    }
    apiClient.estimateDataset(payload)
      .then((est) => {
        if (!current) return;
        setEstimate(est);
        setEstimateError(null);
      })
      .catch((err) => {
        if (!current) return;
        setEstimateError(err.message);
      });
    return () => { current = false; };
  }, [payload]);

  const handleGenerateDataset = async (allScenarios = false) => {
    setBusy('generate');
    setErrorMessage(null);
    setStatusMessage(null);
    const created: string[] = [];
    try {
      const presets = allScenarios ? SCENARIOS : [preset];
      const requests = presets.map((name) => ({
        scenario: SCENARIOS.find((key) => key === name),
        request: name === preset ? payload : generationPayload(drafts[name] || makeDraft(name, activeConfig)),
      }));
      await Promise.all(requests.map(async ({ request }) => {
        try {
          if (!request.channel_types.length || request.custom_snr_list?.some((value) => !Number.isFinite(value))) {
            throw new Error('Hãy chọn kênh và nhập SNR hợp lệ.');
          }
          await apiClient.estimateDataset(request);
        } catch (error) {
          throw new Error(`${request.dataset_name} — ${(error as Error).message}`);
        }
      }));
      for (const { request, scenario } of requests) {
        setStatusMessage(`Đang tạo ${request.dataset_name} (${created.length + 1}/${requests.length})…`);
        const { run } = await apiClient.createJob('dataset_generate', request, true);
        if (run.status !== 'succeeded' || !run.dataset_id) {
          throw new Error(`${request.dataset_name} — ${run.error_text || 'Không tạo được dataset.'}`);
        }
        onCreated?.(run, scenario);
        created.push(`${request.dataset_name} (${run.dataset_id})`);
      }
      setStatusMessage(`Đã tạo ${created.join(', ')}.`);
    } catch (err: any) {
      setErrorMessage(err.message || 'Lỗi khi tạo bộ dữ liệu.');
      setStatusMessage(created.length ? `Đã lưu ${created.join(', ')}.` : null);
    } finally {
      setBusy(null);
    }
    if (created.length) {
      try { await onDatasetsChanged(); }
      catch (err) { setErrorMessage((err as Error).message); }
    }
  };

  const toggleChannel = (ch: string) => {
    updateDraft({ channels: selectedChannels.includes(ch)
      ? selectedChannels.filter((c) => c !== ch) : [...selectedChannels, ch] });
  };

  return (
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Tạo tập dữ liệu 3 nhánh A / B / C</h3>
              <p className="card-subtitle">
                Thiết lập điều kiện phát - kênh - thu, ước tính dung lượng và đóng gói tệp .npz
              </p>
            </div>
          </div>

          {!scenarioOnly && <div className="form-group">
            <label className="form-label" htmlFor={`${fieldsId}-preset`}>Cấu hình OFDM</label>
            <select id={`${fieldsId}-preset`} className="form-select" value={preset} disabled={busy !== null}
              onChange={(e) => setPreset(e.target.value as Preset)}>
              <option value="active">Cấu hình đang dùng ở Phát–Thu</option>
              <option value="TH1">TH1 · Cơ sở</option>
              <option value="TH2">TH2 · Cửa sổ dài hơn</option>
              <option value="TH5">TH5 · Kênh Rayleigh có ISI</option>
              <option value="custom">Tùy chỉnh</option>
            </select>
          </div>}
          {(scenarioOnly || selectedScenario) && <div className="experiment-grid" role="group" aria-label="Chọn kịch bản để chỉnh thông số">
            {SCENARIOS.map((name) => {
              const item = drafts[name] || makeDraft(name, activeConfig);
              return <button key={name} type="button"
                className={`btn ${name === preset ? 'btn-primary' : ''}`} aria-pressed={name === preset}
                disabled={busy !== null}
                onClick={() => { setPreset(name); setErrorMessage(null); }}>
                <span>{name} · {SCENARIO_NAMES[name]}<br />
                  FFT {item.config.nfft} · CP {item.config.cp_length} · {item.frames} khung/điều kiện
                </span>
              </button>;
            })}
          </div>}
          <fieldset className="experiment-controls" disabled={busy !== null} style={{ marginTop: 12 }}>
          {selectedScenario && <legend className="form-label">Thông số {selectedScenario}</legend>}
          {preset !== 'active' && (
            <div className="experiment-grid">
              {([
                ['nfft', 'FFT'], ['cp_length', 'CP'], ['num_payload_symbols', 'Ký hiệu payload'],
                ['num_taps', 'Số tap Rayleigh'], ['seed', 'Seed sinh dữ liệu'],
              ] as const).map(([field, label]) => (
                <label key={field} className="form-group">
                  <span className="form-label">{label}</span>
                  <input className="form-input" type="number" min={0} value={draft.config[field]}
                    onChange={(e) => updateDraft({ config: { ...draft.config, [field]: Number(e.target.value) } })} />
                </label>
              ))}
              <label className="form-group">
                <span className="form-label">Cho phép ISI</span>
                <input type="checkbox" checked={draft.config.allow_isi}
                  onChange={(e) => updateDraft({ config: { ...draft.config, allow_isi: e.target.checked } })} />
              </label>
            </div>
          )}
          <div className="form-group">
            <label className="form-label" htmlFor={`${fieldsId}-name`}>Tên tập dữ liệu</label>
            <input
              id={`${fieldsId}-name`}
              type="text"
              className="form-input"
              value={datasetName}
              onChange={(e) => updateDraft({ name: e.target.value })}
            />
          </div>

          <div className="form-group">
            <label className="form-label" htmlFor={`${fieldsId}-snr-mode`}>Chế độ dải SNR</label>
            <select
              id={`${fieldsId}-snr-mode`}
              className="form-select"
              value={snrMode}
              onChange={(e) => updateDraft({ snrMode: e.target.value as DatasetDraft['snrMode'] })}
            >
              <option value="demo">Demo nhanh (0, 10, 20 dB — 3 mức)</option>
              <option value="full">Đầy đủ (-10 đến 20 dB, bước 2 dB — 16 mức)</option>
              <option value="custom">Tùy chỉnh danh sách SNR</option>
            </select>
          </div>

          {snrMode === 'custom' && (
            <div className="form-group">
              <label className="form-label" htmlFor={`${fieldsId}-snrs`}>Danh sách SNR tùy chỉnh (dB)</label>
              <input
                id={`${fieldsId}-snrs`}
                type="text"
                className="form-input mono"
                value={customSnrStr}
                onChange={(e) => updateDraft({ snr: e.target.value })}
              />
            </div>
          )}

          <div className="form-group">
            <label className="form-label" htmlFor={`${fieldsId}-frames`}>Số khung mỗi điều kiện (điều chế × kênh × SNR)</label>
            <input
              id={`${fieldsId}-frames`}
              type="number"
              min="1"
              max="5000"
              className="form-input mono"
              value={framesPerCondition}
              onChange={(e) => updateDraft({ frames: Number(e.target.value) })}
            />
          </div>

          <div className="form-group">
            <label className="form-label">Kênh truyền đưa vào dữ liệu</label>
            <div style={{ display: 'flex', gap: 14, marginTop: 4, flexWrap: 'wrap' }}>
              {(preset === 'active' ? activeConfig.channel_types : ['awgn', 'rayleigh']).map((ch) => (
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
                  {' · '}Cửa sổ <strong>L = {estimate.window_length}</strong>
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
            onClick={() => handleGenerateDataset()}
          >
            {busy === 'generate' ? 'Đang tạo dữ liệu...' : selectedScenario ? `Tạo dataset ${selectedScenario}` : 'Tạo dữ liệu'}
          </button>
          {selectedScenario && <button type="button" className="btn" style={{ width: '100%', marginTop: 8 }}
            disabled={busy !== null} onClick={() => handleGenerateDataset(true)}>
            Tạo cả ba dataset theo thông số đã chỉnh
          </button>}
          </fieldset>
          {statusMessage && <p role="status" className="banner banner-info">{statusMessage}</p>}
          {errorMessage && <p role="alert" className="banner banner-error">{errorMessage}</p>}
        </div>
  );
}
