/**
 * Screen 5: PyTorch CNN Modulation Classification & Blind Receiver Module (`Web/frontend/src/pages/CnnPage.tsx`).
 *
 * Implements the complete 3-area architecture per `Web/ofdm_cnn_module_web_prompt.md`:
 * - Khu vực 1: Bộ dữ liệu .npz & Kiểm tra phân tách Train / Validation / Test
 * - Khu vực 2: Huấn luyện & Đánh giá mạng CNN trên 3 nhánh A / B / C
 * - Khu vực 3: Đối chiếu "Bộ thu KHÔNG CÓ CNN" vs "Bộ thu CÓ CNN phía thu" (Blind Receiver Demo)
 *
 * Features:
 * - 100% Vietnamese UI text, scientifically rigorous, no fake data or mock timers.
 * - Consistent branch colors: A = Blue (#2563eb), B = Orange (#ea580c), C = Purple (#7c3aed).
 * - Live training/eval progress monitoring and background cancellation.
 * - Interactive Plotly charts for training curves, Accuracy vs SNR with random baseline, and confusion matrix.
 * - Side-by-side physical vs intelligent blind receiver comparison with constellation and BER recovery.
 */

import React, { useEffect, useMemo, useRef, useState } from 'react';
import { apiClient } from '../api/client';
import { CollapsibleSection } from '../components/CollapsibleSection';
import { PlotView } from '../components/PlotView';
import { CnnFlowView } from '../components/CnnFlowView';
import { CnnScenarioExperiment, type CnnArea } from '../components/CnnScenarioExperiment';
import type {
  CNNReadinessStatus,
  CNNReceiverCompareRequest,
  CNNReceiverCompareResponse,
  CNNRunDetail,
  CNNRunSummary,
  DatasetRecord,
  JobRecord,
  OFDMConfigData,
  RunRecord,
} from '../types/api';

interface CnnPageProps {
  onOpenTestData: () => void;
  datasets: DatasetRecord[];
  initialReadiness: CNNReadinessStatus | null;
  activeConfig: OFDMConfigData;
  onDatasetsChanged: () => Promise<void>;
  onRunCompleted: (run: RunRecord) => void;
}

export const CnnPage: React.FC<CnnPageProps> = ({
  datasets, initialReadiness, activeConfig, onDatasetsChanged, onRunCompleted,onOpenTestData,
}) => {
  // Navigation tabs for the 3 main areas
  const [activeArea, setActiveArea] = useState<CnnArea>('train');
  const [workflow] = useState<'scenarios' | 'single'>('scenarios');
  const singleDataset = workflow === 'single';

  // General & Dataset State
  const [readiness, setReadiness] = useState<CNNReadinessStatus | null>(initialReadiness);
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>(
    datasets[0]?.dataset_id || ''
  );

  // CNN Runs & Details
  const [cnnRuns, setCnnRuns] = useState<CNNRunSummary[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string>('');
  const [selectedRunSeed, setSelectedRunSeed] = useState<number | undefined>(undefined);
  const [runDetail, setRunDetail] = useState<CNNRunDetail | null>(null);
  const [loadingRunDetail, setLoadingRunDetail] = useState<boolean>(false);

  // Training & Eval Form State
  const [branch, setBranch] = useState<'A' | 'B' | 'C' | 'ALL'>('ALL');
  const [batchSize, setBatchSize] = useState<number>(64);
  const [epochs, setEpochs] = useState<number>(30);
  const [learningRate, setLearningRate] = useState<number>(0.001);
  const [weightDecay, setWeightDecay] = useState<number>(0.0001);
  const optimizer = 'adam' as const;
  const checkpointMetric = 'val_loss' as const;
  const [device, setDevice] = useState<'auto' | 'cpu' | 'cuda'>('auto');
  const [trainingSeed, setTrainingSeed] = useState<number>(2026);
  const [earlyStoppingPatience, setEarlyStoppingPatience] = useState<number>(8);

  const [configValidationMsg, setConfigValidationMsg] = useState<string | null>(null);
  const [configValidationErrors, setConfigValidationErrors] = useState<
    Array<{ field: string; reason: string; suggestion: string }>
  >([]);

  // Active Job (Train / Eval) State
  const [activeJob, setActiveJob] = useState<JobRecord | null>(null);
  const [jobError, setJobError] = useState<string | null>(null);
  const pollingRef = useRef<number | null>(null);

  // Sub-tabs in Area 2 (Results Panel)
  const [resultSubTab, setResultSubTab] = useState<'curves' | 'snr_eval' | 'confusion'>('curves');
  const [selectedBranchView, setSelectedBranchView] = useState<'A' | 'B' | 'C'>('C');
  const [snrFilterChannel, setSnrFilterChannel] = useState<'overall' | 'awgn' | 'rayleigh'>('overall');
  const [cmMode, setCmMode] = useState<'counts' | 'norm'>('norm');
  const [cmChannelFilter, setCmChannelFilter] = useState<'overall' | 'awgn' | 'rayleigh'>('overall');

  // Area 3 (Receiver Compare) State
  const [compareSourceMode, setCompareSourceMode] = useState<'simulate' | 'dataset'>('simulate');
  const [compareFrameId, setCompareFrameId] = useState<number>(1);
  const [compareModType, setCompareModType] = useState<string>('16QAM');
  const [compareChannelType, setCompareChannelType] = useState<string>('rayleigh');
  const [compareSnrDb, setCompareSnrDb] = useState<number>(15);
  const [compareSeed, setCompareSeed] = useState<number>(2026);
  const [compareBranch, setCompareBranch] = useState<string>('C');
  const [compareAssumedMod, setCompareAssumedMod] = useState<string>('16QAM');
  const [compareLoading, setCompareLoading] = useState<boolean>(false);
  const [compareResult, setCompareResult] = useState<CNNReceiverCompareResponse | null>(null);
  const [compareError, setCompareError] = useState<string | null>(null);
  const [constellationTab, setConstellationTab] = useState<'C' | 'B'>('C');

  const selectRun = (runId: string) => {
    setSelectedRunId(runId);
    setSelectedRunSeed(undefined);
    setCompareResult(null);
  };

  const renderSeedSelector = (compact = false) => runDetail && (
    <div className="form-group" style={compact ? { marginBottom: 0, flex: 1 } : undefined}>
      <label className="form-label">Seed</label>
      <select className="form-select" value={selectedRunSeed ?? runDetail.training_seed ?? ''}
        onChange={(event) => { setSelectedRunSeed(Number(event.target.value)); setCompareResult(null); }}>
        {runDetail.available_seeds.map((seed) => <option key={seed} value={seed}>{seed}</option>)}
      </select>
    </div>
  );

  // Initialize selected dataset
  useEffect(() => {
    if (selectedDatasetId && !datasets.some((dataset) => dataset.dataset_id === selectedDatasetId)) {
      setSelectedDatasetId('');
    }
  }, [datasets, selectedDatasetId]);

  // Load readiness when dataset changes
  useEffect(() => {
    apiClient
      .getCnnReadiness(selectedDatasetId || undefined)
      .then(setReadiness)
      .catch(() => {});
  }, [selectedDatasetId]);

  // Fetch CNN runs list
  const refreshCnnRuns = async () => {
    try {
      const res = await apiClient.listCnnRuns();
      setCnnRuns(res.items || []);
      if (res.items.length > 0 && !selectedRunId) {
        selectRun(res.items[0].run_id);
      }
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    refreshCnnRuns();
  }, []);

  // Keep results bound to the selected run and checkpoint seed.
  useEffect(() => {
    let cancelled = false;
    setRunDetail(null);
    if (!selectedRunId) { setLoadingRunDetail(false); return; }
    setLoadingRunDetail(true);
    apiClient.getCnnRun(selectedRunId, selectedRunSeed)
      .then((detail) => {
        if (cancelled) return;
        setRunDetail(detail);
        const available = Object.keys(detail.branch_details || {});
        if (available.length > 0 && !available.includes(selectedBranchView)) {
          setSelectedBranchView(available[0] as 'A' | 'B' | 'C');
        }
        if (available.length > 0 && !available.includes(compareBranch)) setCompareBranch(available[0]);
      })
      .catch((error) => { if (!cancelled) setJobError(error.message); })
      .finally(() => { if (!cancelled) setLoadingRunDetail(false); });
    return () => { cancelled = true; };
  }, [selectedRunId, selectedRunSeed]);

  // Clean up polling on unmount
  useEffect(() => {
    return () => {
      if (pollingRef.current) {
        window.clearInterval(pollingRef.current);
      }
    };
  }, []);

  // Validate Training Configuration
  const handleValidateTrainConfig = async () => {
    setConfigValidationMsg(null);
    setConfigValidationErrors([]);
    const candidate = {
      dataset_id: selectedDatasetId || '',
      branch,
      batch_size: Number(batchSize),
      epochs: Number(epochs),
      learning_rate: Number(learningRate),
      weight_decay: Number(weightDecay),
      optimizer,
      checkpoint_metric: checkpointMetric,
      device,
    };
    try {
      const res = await apiClient.validateCnnTrainConfig(candidate);
      if (res.valid) {
        setConfigValidationMsg(
          'Cấu hình huấn luyện hoàn toàn hợp lệ và tương thích với mô hình CNN 1D.'
        );
      } else {
        setConfigValidationErrors(res.errors || []);
      }
    } catch (err: any) {
      setConfigValidationErrors([
        {
          field: 'Hệ thống',
          reason: err.message || 'Lỗi khi kiểm tra cấu hình',
          suggestion: 'Vui lòng kiểm tra lại kết nối backend',
        },
      ]);
    }
  };

  // Start Training Job
  const handleStartTraining = async () => {
    if (!selectedDatasetId) {
      alert('Vui lòng chọn bộ dữ liệu trước khi huấn luyện.');
      return;
    }
    setJobError(null);
    try {
      const payload = {
        dataset_id: selectedDatasetId,
        branch,
        epochs: Number(epochs),
        batch_size: Number(batchSize),
        learning_rate: Number(learningRate),
        weight_decay: Number(weightDecay),
        optimizer,
        checkpoint_metric: checkpointMetric,
        device,
        seed: Number(trainingSeed),
        patience: Number(earlyStoppingPatience),
      };

      const { job } = await apiClient.createJob('cnn_train', payload, false);
      setActiveJob(job);

      // Start Polling
      if (pollingRef.current) window.clearInterval(pollingRef.current);
      pollingRef.current = window.setInterval(async () => {
        try {
          const { job: currentJob, run: currentRun } = await apiClient.getJob(job.job_id);
          setActiveJob(currentJob);

          if (
            currentJob.status === 'succeeded' ||
            currentJob.status === 'failed' ||
            currentJob.status === 'cancelled'
          ) {
            if (pollingRef.current) window.clearInterval(pollingRef.current);
            pollingRef.current = null;

            if (currentJob.status === 'succeeded') {
              await refreshCnnRuns();
              if (currentRun) {
                onRunCompleted(currentRun);
              }
              if (currentRun?.run_id) {
                selectRun(currentRun.run_id);
              }
            } else if (currentJob.status === 'failed') {
              setJobError(currentJob.error_text || 'Tiến trình huấn luyện thất bại.');
            }
          }
        } catch (pollErr: any) {
          if (pollingRef.current) window.clearInterval(pollingRef.current);
          pollingRef.current = null;
        }
      }, 700);
    } catch (err: any) {
      setJobError(err.message || 'Không thể khởi chạy tiến trình huấn luyện.');
    }
  };

  // Start Evaluation Job on Test Split
  const handleStartEvaluation = async () => {
    if (!selectedRunId) return;
    const targetRunId = selectedRunId;
    setJobError(null);
    try {
      const payload = {
        target_run_id: targetRunId,
        run_id: targetRunId,
        dataset_id: runDetail?.dataset_id || null,
        split: 'test',
        branch: branch === 'ALL' ? 'ALL' : branch,
        device,
      };

      const { job } = await apiClient.createJob('cnn_evaluate', payload, false);
      setActiveJob(job);

      if (pollingRef.current) window.clearInterval(pollingRef.current);
      pollingRef.current = window.setInterval(async () => {
        try {
          const { job: currentJob, run: currentRun } = await apiClient.getJob(job.job_id);
          setActiveJob(currentJob);

          if (
            currentJob.status === 'succeeded' ||
            currentJob.status === 'failed' ||
            currentJob.status === 'cancelled'
          ) {
            if (pollingRef.current) window.clearInterval(pollingRef.current);
            pollingRef.current = null;

            if (currentJob.status === 'succeeded') {
              await refreshCnnRuns();
              if (currentRun) {
                onRunCompleted(currentRun);
              }
              const updatedDetail = await apiClient.getCnnRun(targetRunId, selectedRunSeed);
              setRunDetail(updatedDetail);
            } else if (currentJob.status === 'failed') {
              setJobError(currentJob.error_text || 'Tiến trình đánh giá thất bại.');
            }
          }
        } catch {
          if (pollingRef.current) window.clearInterval(pollingRef.current);
          pollingRef.current = null;
        }
      }, 700);
    } catch (err: any) {
      setJobError(err.message || 'Không thể khởi chạy tiến trình đánh giá.');
    }
  };

  // Cancel Active Job
  const handleCancelJob = async () => {
    if (!activeJob) return;
    try {
      await apiClient.cancelJob(activeJob.job_id);
    } catch (err: any) {
      alert(`Lỗi hủy job: ${err.message}`);
    }
  };

  // Execute Area 3 Receiver Comparison
  const handleRunReceiverCompare = async () => {
    setCompareLoading(true);
    setCompareError(null);
    setCompareResult(null);
    try {
      const req: CNNReceiverCompareRequest = {
        source_mode: compareSourceMode,
        dataset_id: compareSourceMode === 'dataset' ? selectedDatasetId : (runDetail?.dataset_id || undefined),
        frame_id: compareSourceMode === 'dataset' ? Number(compareFrameId) : undefined,
        mod_type: compareSourceMode === 'simulate' ? compareModType : undefined,
        channel_type: compareSourceMode === 'simulate' ? compareChannelType : undefined,
        snr_db: compareSourceMode === 'simulate' ? Number(compareSnrDb) : undefined,
        seed: compareSourceMode === 'simulate' ? Number(compareSeed) : undefined,
        run_id: selectedRunId || undefined,
        training_seed: selectedRunSeed ?? runDetail?.training_seed ?? undefined,
        branch: compareBranch,
        assumed_mod: compareAssumedMod,
      };

      const res = await apiClient.compareReceiver(req);
      setCompareResult(res);
    } catch (err: any) {
      setCompareError(err.message || 'Lỗi khi thực hiện so sánh hai luồng thu.');
    } finally {
      setCompareLoading(false);
    }
  };

  const selectedDataset = datasets.find((d) => d.dataset_id === selectedDatasetId) || null;
  const manifest = readiness?.dataset_manifest || null;
  const splitCounts = manifest?.split_counts || { train: 0, val: 0, test: 0 };
  const totalSplitSamples = splitCounts.train + splitCounts.val + splitCounts.test;

  // Branch Detail currently active in Sub-tabs
  const activeBranchDetail = runDetail?.branch_details?.[selectedBranchView] || null;

  // Prepare Plotly data for Training Curves
  const trainingCurvesData = useMemo(() => {
    if (!activeBranchDetail || !activeBranchDetail.history || activeBranchDetail.history.length === 0) {
      return { lossData: [], accData: [], bestEpoch: null };
    }
    const epochsArr = activeBranchDetail.history.map((h) => h.epoch);
    const trainLoss = activeBranchDetail.history.map((h) => h.train_loss);
    const valLoss = activeBranchDetail.history.map((h) => h.val_loss);
    const trainAcc = activeBranchDetail.history.map((h) => h.train_acc * 100);
    const valAcc = activeBranchDetail.history.map((h) => h.val_acc * 100);

    const branchColor =
      selectedBranchView === 'A' ? '#2563eb' : selectedBranchView === 'B' ? '#ea580c' : '#7c3aed';

    const lossData = [
      {
        x: epochsArr,
        y: trainLoss,
        type: 'scatter',
        mode: 'lines+markers',
        name: 'Train Loss',
        line: { color: branchColor, width: 2.2 },
        marker: { size: 5 },
      },
      {
        x: epochsArr,
        y: valLoss,
        type: 'scatter',
        mode: 'lines+markers',
        name: 'Validation Loss',
        line: { color: '#059669', width: 2.2, dash: 'dash' },
        marker: { size: 5 },
      },
    ];

    const accData = [
      {
        x: epochsArr,
        y: trainAcc,
        type: 'scatter',
        mode: 'lines+markers',
        name: 'Train Acc (%)',
        line: { color: branchColor, width: 2.2 },
        marker: { size: 5 },
      },
      {
        x: epochsArr,
        y: valAcc,
        type: 'scatter',
        mode: 'lines+markers',
        name: 'Validation Acc (%)',
        line: { color: '#059669', width: 2.2, dash: 'dash' },
        marker: { size: 5 },
      },
    ];

    return { lossData, accData, bestEpoch: activeBranchDetail.best_epoch };
  }, [activeBranchDetail, selectedBranchView]);

  // Prepare Plotly data for SNR Curves
  const snrCurvesPlotData = useMemo(() => {
    if (!runDetail || !runDetail.comparative_curves) return [];

    let curveSource = runDetail.comparative_curves.snr_curves_overall;
    if (snrFilterChannel === 'awgn') {
      curveSource = runDetail.comparative_curves.snr_curves_awgn;
    } else if (snrFilterChannel === 'rayleigh') {
      curveSource = runDetail.comparative_curves.snr_curves_rayleigh;
    }

    const traces: any[] = [];
    const colors: Record<string, string> = {
      A: '#2563eb', // Blue
      B: '#ea580c', // Orange
      C: '#7c3aed', // Purple
    };

    const branchNames: Record<string, string> = {
      A: 'Nhánh A (Thời gian sau bỏ CP)',
      B: 'Nhánh B (Tần số sau FFT)',
      C: 'Nhánh C (Tần số sau ZF)',
    };

    const allSnrSet = new Set<number>();

    ['A', 'B', 'C'].forEach((br) => {
      const brData = curveSource?.[br];
      if (brData && Object.keys(brData).length > 0) {
        const sortedEntries = Object.entries(brData).sort(
          ([left], [right]) => Number(left) - Number(right)
        );
        const sortedSnrs = sortedEntries.map(([snrKey]) => Number(snrKey));
        sortedSnrs.forEach((val) => allSnrSet.add(val));
        const accuracies = sortedEntries.map(([, val]) =>
          val !== null && val !== undefined ? Number(val) * 100 : null
        );

        traces.push({
          x: sortedSnrs,
          y: accuracies,
          type: 'scatter',
          mode: 'lines+markers',
          name: branchNames[br] || `Nhánh ${br}`,
          line: { color: colors[br] || '#0f172a', width: 2.8 },
          marker: { size: 7 },
        });
      }
    });

    const snrValues = Array.from(allSnrSet).sort((a, b) => a - b);
    const randomBaselinePct = Number(((runDetail.comparative_curves.random_baseline ?? 1 / 3) * 100).toFixed(2));

    // Add Random Guess Baseline (33.33%)
    if (snrValues.length > 0) {
      traces.push({
        x: [snrValues[0], snrValues[snrValues.length - 1]],
        y: [randomBaselinePct, randomBaselinePct],
        type: 'scatter',
        mode: 'lines',
        name: `Đoán ngẫu nhiên (${randomBaselinePct.toFixed(1)}%)`,
        line: { color: '#94a3b8', width: 1.8, dash: 'dot' },
      });
    }

    return traces;
  }, [runDetail, snrFilterChannel]);

  const checklist = readiness?.checklist || [];
  const checklistReadyCount = checklist.filter((item) => item.ready).length;

  return (
    <div>
      {/* Navigation Tabs */}
      <div className="sub-tabs" style={{ marginBottom: 16 }}>
        {singleDataset && <button
          type="button"
          className={`sub-tab-btn ${activeArea === 'dataset' ? 'active' : ''}`}
          onClick={() => setActiveArea('dataset')}
        >
          Khu vực 1: Dữ liệu & Split
        </button>}
        <button
          type="button"
          className={`sub-tab-btn ${activeArea === 'train' ? 'active' : ''}`}
          onClick={() => setActiveArea('train')}
        >
          Khu vực 1: Huấn luyện RAM/GPU
        </button>
        <button
          type="button"
          className={`sub-tab-btn ${activeArea === 'compare' ? 'active' : ''}`}
          onClick={() => setActiveArea('compare')}
        >
          Khu vực 2: Kiểm thử & Quan sát
        </button>
        <button
          type="button"
          className={`sub-tab-btn ${activeArea === 'flow' ? 'active' : ''}`}
          onClick={() => setActiveArea('flow')}
        >
          Khu vực 3: Luồng tín hiệu CNN
        </button>
      </div>
      <div hidden={singleDataset}>
        <CnnScenarioExperiment datasets={datasets} active={!singleDataset} area={activeArea}
          activeConfig={activeConfig} onDatasetsChanged={onDatasetsChanged}
          onRunCompleted={onRunCompleted} onGoTo={setActiveArea} onOpenTestData={onOpenTestData} />
      </div>
      {singleDataset && activeArea === 'flow' && <CnnFlowView datasets={datasets} runs={cnnRuns} />}

      {/* ========================================================================= */}
      {/* KHU VỰC 1: DỮ LIỆU & PHÂN TÁCH SPLIT                                      */}
      {/* ========================================================================= */}
      {singleDataset && activeArea === 'dataset' && (
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">Tập dữ liệu & Phân tách Train / Val / Test</h2>
            <span className={`status-badge ${splitCounts.test > 0 ? 'status-pass' : 'status-warn'}`}>
              {splitCounts.test > 0 ? 'Đủ 3 tập' : 'Thiếu tập Test'}
            </span>
          </div>

          <div className="form-group" style={{ maxWidth: 460, marginBottom: 14 }}>
            <label className="form-label">Bộ dữ liệu (.npz)</label>
            <select
              className="form-select"
              value={selectedDatasetId}
              title={selectedDataset?.npz_path || ''}
              onChange={(e) => setSelectedDatasetId(e.target.value)}
            >
              <option value="">-- Chọn bộ dữ liệu --</option>
              {datasets.map((ds) => (
                <option key={ds.dataset_id} value={ds.dataset_id}>
                  {ds.name}
                </option>
              ))}
            </select>
          </div>

          {splitCounts.test === 0 && (
            <div className="banner banner-warn">
              <span>
                Bộ <code className="mono">{selectedDataset?.name}</code> chưa có mẫu Test (0 khung). Hãy chọn bộ dữ liệu khác hoặc sinh mới ở tab <strong>Dữ liệu</strong> để đánh giá tổng quát hóa.
              </span>
            </div>
          )}

          {/* Compact Split Table */}
          <div className="table-wrap" style={{ marginBottom: 14 }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Tập</th>
                  <th>Số khung</th>
                  <th>Tỷ lệ</th>
                  <th>Trạng thái</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td style={{ fontWeight: 700, color: '#1e40af' }}>Train</td>
                  <td className="mono" style={{ fontWeight: 700 }}>{splitCounts.train.toLocaleString('vi-VN')}</td>
                  <td className="mono">
                    {totalSplitSamples > 0 ? `${((splitCounts.train / totalSplitSamples) * 100).toFixed(1)}%` : '0%'}
                  </td>
                  <td>
                    <span className={`status-badge ${splitCounts.train > 0 ? 'status-pass' : 'status-fail'}`}>
                      {splitCounts.train > 0 ? 'Đạt' : 'Thiếu'}
                    </span>
                  </td>
                </tr>
                <tr>
                  <td style={{ fontWeight: 700, color: '#059669' }}>Validation</td>
                  <td className="mono" style={{ fontWeight: 700 }}>{splitCounts.val.toLocaleString('vi-VN')}</td>
                  <td className="mono">
                    {totalSplitSamples > 0 ? `${((splitCounts.val / totalSplitSamples) * 100).toFixed(1)}%` : '0%'}
                  </td>
                  <td>
                    <span className={`status-badge ${splitCounts.val > 0 ? 'status-pass' : 'status-fail'}`}>
                      {splitCounts.val > 0 ? 'Đạt' : 'Thiếu'}
                    </span>
                  </td>
                </tr>
                <tr>
                  <td style={{ fontWeight: 700, color: '#7c3aed' }}>Test</td>
                  <td className="mono" style={{ fontWeight: 700 }}>{splitCounts.test.toLocaleString('vi-VN')}</td>
                  <td className="mono">
                    {totalSplitSamples > 0 ? `${((splitCounts.test / totalSplitSamples) * 100).toFixed(1)}%` : '0%'}
                  </td>
                  <td>
                    <span className={`status-badge ${splitCounts.test > 0 ? 'status-pass' : 'status-warn'}`}>
                      {splitCounts.test > 0 ? 'Đạt' : '0 mẫu'}
                    </span>
                  </td>
                </tr>
              </tbody>
            </table>
          </div>

          {/* Compact Manifest KPIs */}
          {manifest && (
            <div className="grid-3" style={{ marginBottom: 14 }}>
              <div className="kpi-box">
                <div className="kpi-label">Tensor đầu vào</div>
                <div className="kpi-value mono">
                  ({manifest.input_shape.join(', ')}) {manifest.dtype}
                </div>
              </div>
              <div className="kpi-box">
                <div className="kpi-label">Lớp điều chế (K = {manifest.modulations.length})</div>
                <div className="kpi-value" style={{ fontSize: 16 }}>
                  {manifest.modulations.join(', ')}
                </div>
              </div>
              <div className="kpi-box">
                <div className="kpi-label">Kênh & SNR</div>
                <div className="kpi-value" style={{ fontSize: 16 }}>
                  {manifest.channel_types?.join(', ') || 'AWGN, Rayleigh'}
                </div>
                <div className="kpi-sub">
                  {manifest.snrs ? `${manifest.snrs[0]} → ${manifest.snrs[manifest.snrs.length - 1]} dB` : 'Đa mức SNR'}
                </div>
              </div>
            </div>
          )}

          {checklist.length > 0 && (
            <CollapsibleSection
              title={`Kiểm tra sẵn sàng (${checklistReadyCount}/${checklist.length} đạt)`}
              defaultOpen={checklistReadyCount < checklist.length}
            >
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Tiêu chí</th>
                      <th>Trạng thái</th>
                      <th>Chi tiết</th>
                    </tr>
                  </thead>
                  <tbody>
                    {checklist.map((item) => (
                      <tr key={item.key}>
                        <td style={{ fontWeight: 600 }}>{item.label}</td>
                        <td>
                          <span className={`status-badge ${item.ready ? 'status-pass' : 'status-warn'}`}>
                            {item.ready ? 'Đạt' : 'Chưa đạt'}
                          </span>
                        </td>
                        <td>{item.detail}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </CollapsibleSection>
          )}

          <div style={{ marginTop: 14, display: 'flex', justifyContent: 'flex-end' }}>
            <button type="button" className="btn btn-primary" onClick={() => setActiveArea('train')}>
              Sang Khu vực 2: Huấn luyện →
            </button>
          </div>
        </div>
      )}

      {/* ========================================================================= */}
      {/* KHU VỰC 2: HUẤN LUYỆN & ĐÁNH GIÁ MẠNG CNN TRÊN 3 NHÁNH A / B / C           */}
      {/* ========================================================================= */}
      {singleDataset && activeArea === 'train' && (
        <div>
          {/* Active Job Progress Card */}
          {activeJob && (activeJob.status === 'running' || activeJob.status === 'queued') && (
            <div className="card" style={{ borderLeft: '4px solid #2563eb', marginBottom: 16 }}>
              <div className="card-header">
                <div>
                  <h3 className="card-title" style={{ color: '#1e40af' }}>
                    {activeJob.job_type === 'cnn_train' ? 'Đang huấn luyện mạng CNN...' : 'Đang đánh giá mạng CNN...'}
                  </h3>
                  <p className="card-subtitle">
                    {activeJob.current_step || 'Đang khởi tạo luồng xử lý PyTorch...'}
                  </p>
                </div>
                <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                  <span className="status-badge status-running">Đang thực thi</span>
                  <button
                    type="button"
                    className="btn btn-danger btn-sm"
                    onClick={handleCancelJob}
                  >
                    Hủy tiến trình
                  </button>
                </div>
              </div>

              {/* Real Progress Bar */}
              <div style={{ background: '#e2e8f0', borderRadius: 999, height: 10, overflow: 'hidden', margin: '8px 0' }}>
                <div
                  style={{
                    background: 'linear-gradient(90deg, #2563eb 0%, #7c3aed 100%)',
                    height: '100%',
                    width: `${Math.round((activeJob.progress_ratio || 0) * 100)}%`,
                    transition: 'width 0.3s ease',
                  }}
                />
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12.5, color: '#64748b' }}>
                <span>Tiến độ thực tế: {Math.round((activeJob.progress_ratio || 0) * 100)}%</span>
                <span className="mono">Job ID: {activeJob.job_id}</span>
              </div>
            </div>
          )}

          {jobError && (
            <div className="banner banner-error">
              <span>{jobError}</span>
              <button type="button" className="btn btn-sm" onClick={() => setJobError(null)}>
                Đóng
              </button>
            </div>
          )}

          {/* Workbench 2-Column Layout */}
          <div className="workbench-layout">
            {/* Left Column: Form Controls & Run Picker */}
            <div>
              {/* Run Selector Card */}
              <div className="card" style={{ marginTop: 0 }}>
                <div className="card-header">
                  <h3 className="card-title" style={{ fontSize: 15 }}>Lượt chạy đã lưu</h3>
                  <button type="button" className="btn btn-sm" onClick={refreshCnnRuns}>
                    Làm mới
                  </button>
                </div>

                <div className="form-group">
                  <label className="form-label">Lượt chạy (Run)</label>
                  <select
                    className="form-select"
                    value={selectedRunId}
                    onChange={(e) => selectRun(e.target.value)}
                  >
                    <option value="">-- Chọn lượt chạy --</option>
                    {cnnRuns.map((r) => (
                      <option key={r.run_id} value={r.run_id}>
                        {r.title} ({r.branches?.join(', ') || 'A,B,C'})
                      </option>
                    ))}
                  </select>
                </div>

                {renderSeedSelector()}
                {runDetail && (
                  <div style={{ fontSize: 12.5, color: '#475569' }}>
                    Dataset: <strong>{runDetail.dataset_name || runDetail.effective_config?.dataset_name || 'N/A'}</strong> · Split: <span className="mono">{runDetail.split_evaluated}</span>
                  </div>
                )}
              </div>

              {/* Training Configuration Card */}
              <div className="card">
                <div className="card-header">
                  <h3 className="card-title" style={{ fontSize: 15 }}>Huấn luyện mới</h3>
                </div>

                <div className="form-group">
                  <label className="form-label">Bộ dữ liệu</label>
                  <select
                    className="form-select"
                    value={selectedDatasetId}
                    onChange={(e) => setSelectedDatasetId(e.target.value)}
                  >
                    {datasets.map((ds) => (
                      <option key={ds.dataset_id} value={ds.dataset_id}>
                        {ds.name}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="form-group">
                  <label className="form-label">Nhánh huấn luyện</label>
                  <select
                    className="form-select"
                    value={branch}
                    onChange={(e) => setBranch(e.target.value as 'A' | 'B' | 'C' | 'ALL')}
                  >
                    <option value="ALL">Cả 3 nhánh (A, B, C)</option>
                    <option value="A">Nhánh A (Thời gian)</option>
                    <option value="B">Nhánh B (Sau FFT)</option>
                    <option value="C">Nhánh C (Sau ZF)</option>
                  </select>
                </div>

                <div className="grid-2">
                  <div className="form-group">
                    <label className="form-label">Epochs</label>
                    <input
                      type="number"
                      className="form-input mono"
                      value={epochs}
                      onChange={(e) => setEpochs(Number(e.target.value))}
                      min={1}
                      max={200}
                    />
                  </div>

                  <div className="form-group">
                    <label className="form-label">Batch size</label>
                    <input
                      type="number"
                      className="form-input mono"
                      value={batchSize}
                      onChange={(e) => setBatchSize(Number(e.target.value))}
                      min={16}
                      max={512}
                    />
                  </div>

                  <div className="form-group">
                    <label className="form-label">Learning rate</label>
                    <input
                      type="number"
                      step="any"
                      className="form-input mono"
                      value={learningRate}
                      onChange={(e) => setLearningRate(Number(e.target.value))}
                    />
                  </div>

                  <div className="form-group">
                    <label className="form-label">Patience</label>
                    <input
                      type="number"
                      className="form-input mono"
                      value={earlyStoppingPatience}
                      onChange={(e) => setEarlyStoppingPatience(Number(e.target.value))}
                      min={2}
                      max={30}
                    />
                  </div>
                </div>

                <div className="form-group">
                  <label className="form-label">Thiết bị</label>
                  <select
                    className="form-select"
                    value={device}
                    onChange={(e) => setDevice(e.target.value as 'auto' | 'cpu' | 'cuda')}
                  >
                    <option value="auto">Tự động (GPU/CPU)</option>
                    <option value="cpu">CPU</option>
                    <option value="cuda">GPU (CUDA)</option>
                  </select>
                </div>

                {/* Collapsible Advanced Options */}
                <CollapsibleSection title="Tùy chọn nâng cao" defaultOpen={false}>
                  <div style={{ display: 'grid', gap: 10 }}>
                    <div className="grid-2">
                      <div className="form-group" style={{ marginBottom: 0 }}>
                        <label className="form-label">Seed</label>
                        <input
                          type="number"
                          className="form-input mono"
                          value={trainingSeed}
                          onChange={(e) => setTrainingSeed(Number(e.target.value))}
                        />
                      </div>
                      <div className="form-group" style={{ marginBottom: 0 }}>
                        <label className="form-label">Weight decay</label>
                        <input
                          type="number"
                          step="any"
                          className="form-input mono"
                          value={weightDecay}
                          onChange={(e) => setWeightDecay(Number(e.target.value))}
                        />
                      </div>
                    </div>
                    <div style={{ fontSize: 12, color: '#64748b' }}>
                      Adam · Lưu theo <span className="mono">val_loss</span> tốt nhất · CNN1D (50.499 tham số)
                    </div>
                  </div>
                </CollapsibleSection>

                {/* Quick actions & validation buttons */}
                <div style={{ display: 'grid', gap: 8, marginTop: 14 }}>
                  <button
                    type="button"
                    className="btn btn-primary"
                    onClick={handleStartTraining}
                    disabled={activeJob?.status === 'running'}
                  >
                    Bắt đầu huấn luyện
                  </button>

                  <div style={{ display: 'flex', gap: 6 }}>
                    <button
                      type="button"
                      className="btn btn-sm"
                      style={{ flex: 1 }}
                      onClick={handleStartEvaluation}
                      disabled={activeJob?.status === 'running' || !selectedRunId}
                      title="Đánh giá mọi checkpoint/seed trong lượt chạy trên tập Test"
                    >
                      Đánh giá Test
                    </button>
                    <button
                      type="button"
                      className="btn btn-sm"
                      style={{ flex: 1 }}
                      onClick={handleValidateTrainConfig}
                    >
                      Kiểm tra cấu hình
                    </button>
                  </div>
                </div>

                {configValidationMsg && (
                  <div className="banner banner-pass" style={{ marginTop: 10, marginBottom: 0 }}>
                    <span>{configValidationMsg}</span>
                  </div>
                )}
                {configValidationErrors.length > 0 && (
                  <div className="banner banner-error" style={{ marginTop: 10, marginBottom: 0, display: 'block' }}>
                    {configValidationErrors.map((err, i) => (
                      <div key={i}>
                        <strong>{err.field}:</strong> {err.reason} ({err.suggestion})
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>

            {/* Right Column: Direct Live Visual Results & Sub-tabs */}
            <div>
              {loadingRunDetail ? (
                <div className="card" style={{ textAlign: 'center', padding: '40px 20px', color: '#64748b' }}>
                  Đang tải chi tiết kết quả lượt chạy...
                </div>
              ) : !runDetail ? (
                <div className="card" style={{ textAlign: 'center', padding: '48px 20px', color: '#64748b' }}>
                  <div style={{ fontSize: 16, fontWeight: 600, color: '#334155', marginBottom: 6 }}>
                    Chưa chọn hoặc chưa có kết quả lượt chạy CNN
                  </div>
                  <div>
                    Hãy bấm nút <strong>"Bắt đầu huấn luyện CNN"</strong> ở cột trái hoặc chọn một lượt chạy có sẵn từ danh sách để xem biểu đồ và chỉ số đánh giá.
                  </div>
                </div>
              ) : (
                <div className="card" style={{ marginTop: 0 }}>
                  {/* Results Header */}
                  <div className="card-header">
                    <div>
                      <h3 className="card-title">Kết quả: {runDetail.run_id}</h3>
                      <p className="card-subtitle">
                        Split: <strong className="mono">{runDetail.split_evaluated.toUpperCase()}</strong> · {runDetail.class_names?.join(', ')}
                      </p>
                    </div>

                    <div style={{ display: 'flex', gap: 6 }}>
                      {Object.keys(runDetail.branch_details || {}).map((bKey) => (
                        <span key={bKey} className={`branch-pill-${bKey}`}>
                          Nhánh {bKey}
                        </span>
                      ))}
                    </div>
                  </div>

                  {/* 3 Results Sub-tabs */}
                  <div className="sub-tabs">
                    <button
                      type="button"
                      className={`sub-tab-btn ${resultSubTab === 'curves' ? 'active' : ''}`}
                      onClick={() => setResultSubTab('curves')}
                    >
                      1. Quá trình học
                    </button>
                    <button
                      type="button"
                      className={`sub-tab-btn ${resultSubTab === 'snr_eval' ? 'active' : ''}`}
                      onClick={() => setResultSubTab('snr_eval')}
                    >
                      2. Accuracy theo SNR
                    </button>
                    <button
                      type="button"
                      className={`sub-tab-btn ${resultSubTab === 'confusion' ? 'active' : ''}`}
                      onClick={() => setResultSubTab('confusion')}
                    >
                      3. Ma trận nhầm lẫn
                    </button>
                  </div>

                  {/* Sub-tab 1: Training Curves */}
                  {resultSubTab === 'curves' && (
                    <div>
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 12, flexWrap: 'wrap', gap: 8 }}>
                        <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                          {(['A', 'B', 'C'] as const).map((b) => {
                            const hasBranch = !!runDetail.branch_details[b];
                            return (
                              <button
                                key={b}
                                type="button"
                                className={`btn btn-sm ${selectedBranchView === b ? 'btn-primary' : ''}`}
                                disabled={!hasBranch}
                                onClick={() => setSelectedBranchView(b)}
                              >
                                Nhánh {b}
                              </button>
                            );
                          })}
                        </div>

                        {activeBranchDetail && (
                          <div style={{ fontSize: 12.5, color: '#475569' }}>
                            Best Epoch: <strong className="mono">{activeBranchDetail.best_epoch ?? 'N/A'}</strong> · Val Loss: <strong className="mono">{activeBranchDetail.best_val_loss?.toFixed(4) ?? 'N/A'}</strong> · Val Acc: <strong className="mono">{activeBranchDetail.best_val_acc ? `${(activeBranchDetail.best_val_acc * 100).toFixed(1)}%` : 'N/A'}</strong>
                          </div>
                        )}
                      </div>

                      {activeBranchDetail && activeBranchDetail.history && activeBranchDetail.history.length > 0 ? (
                        <div>
                          <div className="grid-2">
                            <div>
                              <PlotView
                                title={`Loss — Nhánh ${selectedBranchView}`}
                                data={trainingCurvesData.lossData}
                                height={280}
                                layout={{
                                  xaxis: { title: 'Epoch' },
                                  yaxis: { title: 'Loss' },
                                }}
                              />
                            </div>
                            <div>
                              <PlotView
                                title={`Accuracy (%) — Nhánh ${selectedBranchView}`}
                                data={trainingCurvesData.accData}
                                height={280}
                                layout={{
                                  xaxis: { title: 'Epoch' },
                                  yaxis: { title: 'Accuracy (%)', range: [0, 105] },
                                }}
                              />
                            </div>
                          </div>

                          <div style={{ marginTop: 12 }}>
                            <CollapsibleSection title="Bảng lịch sử theo epoch" defaultOpen={false}>
                              <div className="table-wrap" style={{ maxHeight: 240, overflowY: 'auto' }}>
                                <table className="data-table">
                                  <thead>
                                    <tr>
                                      <th>Epoch</th>
                                      <th>Train Loss</th>
                                      <th>Train Acc</th>
                                      <th>Val Loss</th>
                                      <th>Val Acc</th>
                                      <th>Time (s)</th>
                                    </tr>
                                  </thead>
                                  <tbody>
                                    {activeBranchDetail.history.map((h) => {
                                      const isBest = h.epoch === activeBranchDetail.best_epoch;
                                      return (
                                        <tr key={h.epoch} style={isBest ? { background: '#f0fdf4', fontWeight: 600 } : {}}>
                                          <td className="mono">{h.epoch}{isBest ? ' ★' : ''}</td>
                                          <td className="mono">{h.train_loss.toFixed(4)}</td>
                                          <td className="mono">{(h.train_acc * 100).toFixed(2)}%</td>
                                          <td className="mono">{h.val_loss.toFixed(4)}</td>
                                          <td className="mono">{(h.val_acc * 100).toFixed(2)}%</td>
                                          <td className="mono">{h.time_sec.toFixed(2)}</td>
                                        </tr>
                                      );
                                    })}
                                  </tbody>
                                </table>
                              </div>
                            </CollapsibleSection>
                          </div>
                        </div>
                      ) : (
                        <div style={{ padding: '24px 12px', textAlign: 'center', color: '#64748b' }}>
                          Không có lịch sử epoch cho Nhánh {selectedBranchView}.
                        </div>
                      )}
                    </div>
                  )}

                  {/* Sub-tab 2: Comparative Curves & Accuracy vs SNR */}
                  {resultSubTab === 'snr_eval' && (
                    <div>
                      <div className="grid-3" style={{ marginBottom: 14 }}>
                        {(['A', 'B', 'C'] as const).map((b) => {
                          const br = runDetail.branch_details[b];
                          const brClass = `branch-card-${b}`;
                          const brColor = b === 'A' ? '#2563eb' : b === 'B' ? '#ea580c' : '#7c3aed';
                          const agg = runDetail.seed_aggregate?.[b];
                          const seedCount = agg?.overall_accuracy?.seed_count ?? 0;
                          return (
                            <div key={b} className={`card ${brClass}`} style={{ marginTop: 0 }}>
                              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                                <strong style={{ color: brColor, fontSize: 14 }}>Nhánh {b}</strong>
                                <span className={`branch-pill-${b}`}>
                                  {b === 'A' ? 'Sau CP' : b === 'B' ? 'Sau FFT' : 'Sau ZF'}
                                </span>
                              </div>
                              <div className="kpi-value mono" style={{ fontSize: 20, marginTop: 6 }}>
                                {br?.metrics?.overall_accuracy !== undefined
                                  ? `${(br.metrics.overall_accuracy * 100).toFixed(1)}%`
                                  : 'N/A'}
                              </div>
                              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, color: '#475569', marginTop: 4 }}>
                                <span>F1: <strong className="mono">{br?.metrics?.macro_f1?.toFixed(3) ?? 'N/A'}</strong></span>
                                <span>N: <strong className="mono">{br?.metrics?.total_samples ?? 'N/A'}</strong></span>
                              </div>
                              {seedCount > 1 && agg?.overall_accuracy?.mean !== null && (
                                <div style={{ fontSize: 11.5, color: '#64748b', marginTop: 4, borderTop: '1px dashed #e2e8f0', paddingTop: 4 }}>
                                  TB {seedCount} seed: <strong className="mono">{(agg.overall_accuracy.mean * 100).toFixed(1)}% ± {(agg.overall_accuracy.std * 100).toFixed(1)}%</strong>
                                </div>
                              )}
                            </div>
                          );
                        })}
                      </div>

                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10, flexWrap: 'wrap', gap: 8 }}>
                        <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                          <button
                            type="button"
                            className={`btn btn-sm ${snrFilterChannel === 'overall' ? 'btn-primary' : ''}`}
                            onClick={() => setSnrFilterChannel('overall')}
                          >
                            Tổng hợp
                          </button>
                          <button
                            type="button"
                            className={`btn btn-sm ${snrFilterChannel === 'awgn' ? 'btn-primary' : ''}`}
                            onClick={() => setSnrFilterChannel('awgn')}
                          >
                            AWGN
                          </button>
                          <button
                            type="button"
                            className={`btn btn-sm ${snrFilterChannel === 'rayleigh' ? 'btn-primary' : ''}`}
                            onClick={() => setSnrFilterChannel('rayleigh')}
                          >
                            Rayleigh
                          </button>
                        </div>

                        <span style={{ fontSize: 12, color: '#64748b' }}>
                          Mốc ngẫu nhiên: <strong className="mono">33.3%</strong>
                        </span>
                      </div>

                      <PlotView
                        title={`Accuracy theo SNR (dB) — ${
                          snrFilterChannel === 'overall'
                            ? 'Tổng hợp'
                            : snrFilterChannel === 'awgn'
                            ? 'AWGN'
                            : 'Rayleigh'
                        }`}
                        data={snrCurvesPlotData}
                        height={330}
                        layout={{
                          xaxis: { title: 'SNR (dB)', gridcolor: '#e2e8f0' },
                          yaxis: { title: 'Accuracy (%)', range: [0, 105], gridcolor: '#e2e8f0' },
                        }}
                      />

                      {runDetail.latency_benchmark && Object.keys(runDetail.latency_benchmark).length > 0 && (
                        <div style={{ marginTop: 14 }}>
                          <div style={{ fontSize: 13, fontWeight: 700, color: '#334155', marginBottom: 6 }}>
                            Đối chiếu độ trễ suy luận (Batch = 1)
                          </div>
                          <div className="table-wrap">
                            <table className="data-table">
                              <thead>
                                <tr>
                                  <th>Nhánh</th>
                                  <th>Thiết bị</th>
                                  <th>CNN forward (TB / p95)</th>
                                  <th>Toàn nhánh DSP + CNN (TB / p95)</th>
                                  <th>Chi phí DSP</th>
                                </tr>
                              </thead>
                              <tbody>
                                {(['A', 'B', 'C'] as const).map((b) => {
                                  const lat = runDetail.latency_benchmark?.[b];
                                  if (!lat) return null;
                                  return (
                                    <tr key={b}>
                                      <td style={{ fontWeight: 700 }}>Nhánh {b}</td>
                                      <td className="mono">{lat.device.toUpperCase()}</td>
                                      <td className="mono">
                                        {lat.cnn_forward.mean_ms.toFixed(3)} / {lat.cnn_forward.p95_ms.toFixed(3)} ms
                                      </td>
                                      <td className="mono" style={{ fontWeight: 600 }}>
                                        {lat.branch_pipeline.mean_ms.toFixed(3)} / {lat.branch_pipeline.p95_ms.toFixed(3)} ms
                                      </td>
                                      <td className="mono">{lat.dsp_overhead_mean_ms.toFixed(3)} ms</td>
                                    </tr>
                                  );
                                })}
                              </tbody>
                            </table>
                          </div>
                        </div>
                      )}
                    </div>
                  )}

                  {/* Sub-tab 3: Confusion Matrix & Per-Class Metrics */}
                  {resultSubTab === 'confusion' && (() => {
                    const chMap = activeBranchDetail?.confusion_matrices_by_channel || {};
                    const useCh = cmChannelFilter !== 'overall' && !!chMap[cmChannelFilter];
                    const activeRaw = useCh
                      ? chMap[cmChannelFilter]?.raw || []
                      : activeBranchDetail?.confusion_matrix_raw || [];
                    const activeNorm = useCh
                      ? chMap[cmChannelFilter]?.norm || []
                      : activeBranchDetail?.confusion_matrix_norm || [];
                    const perClass =
                      cmChannelFilter === 'overall'
                        ? activeBranchDetail?.metrics?.per_class
                        : activeBranchDetail?.metrics?.per_class_by_channel?.[cmChannelFilter];

                    return (
                      <div>
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14, flexWrap: 'wrap', gap: 8 }}>
                          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                            {(['A', 'B', 'C'] as const).map((b) => (
                              <button
                                key={b}
                                type="button"
                                className={`btn btn-sm ${selectedBranchView === b ? 'btn-primary' : ''}`}
                                onClick={() => setSelectedBranchView(b)}
                                disabled={!runDetail.branch_details[b]}
                              >
                                Nhánh {b}
                              </button>
                            ))}
                            <span style={{ color: '#cbd5e1', alignSelf: 'center' }}>|</span>
                            {(['overall', 'awgn', 'rayleigh'] as const).map((chKey) => {
                              const hasCh = chKey === 'overall' || !!chMap[chKey];
                              const label = chKey === 'overall' ? 'Tổng hợp' : chKey === 'awgn' ? 'AWGN' : 'Rayleigh';
                              return (
                                <button
                                  key={chKey}
                                  type="button"
                                  className={`btn btn-sm ${cmChannelFilter === chKey ? 'btn-primary' : ''}`}
                                  disabled={!hasCh}
                                  onClick={() => setCmChannelFilter(chKey)}
                                >
                                  {label}
                                </button>
                              );
                            })}
                          </div>

                          <div style={{ display: 'flex', gap: 6 }}>
                            <button
                              type="button"
                              className={`btn btn-sm ${cmMode === 'norm' ? 'btn-primary' : ''}`}
                              onClick={() => setCmMode('norm')}
                            >
                              Tỷ lệ (%)
                            </button>
                            <button
                              type="button"
                              className={`btn btn-sm ${cmMode === 'counts' ? 'btn-primary' : ''}`}
                              onClick={() => setCmMode('counts')}
                            >
                              Số mẫu
                            </button>
                          </div>
                        </div>

                        {activeBranchDetail && (activeRaw.length > 0 || activeNorm.length > 0) ? (
                          <div>
                            <div style={{ maxWidth: 480, margin: '0 auto' }}>
                              <div className="table-wrap">
                                <table className="data-table" style={{ textAlign: 'center' }}>
                                  <thead>
                                    <tr>
                                      <th style={{ width: 130 }}>Thực tế \ Dự đoán</th>
                                      {runDetail.class_names?.map((cName) => (
                                        <th key={cName} style={{ textAlign: 'center', fontWeight: 700 }}>
                                          {cName}
                                        </th>
                                      ))}
                                    </tr>
                                  </thead>
                                  <tbody>
                                    {runDetail.class_names?.map((trueName, rowIdx) => {
                                      const rawRow = activeRaw[rowIdx] || [];
                                      const normRow = activeNorm[rowIdx] || [];
                                      return (
                                        <tr key={trueName}>
                                          <td style={{ fontWeight: 700, textAlign: 'left', background: '#f8fafc' }}>
                                            {trueName}
                                          </td>
                                          {runDetail.class_names?.map((_, colIdx) => {
                                            const countVal = rawRow[colIdx] ?? 0;
                                            const rawNormCell = normRow[colIdx];
                                            const isNa = rawNormCell === null || rawNormCell === undefined;
                                            const normVal = isNa ? 0 : rawNormCell;
                                            const isDiagonal = rowIdx === colIdx;
                                            const bgAlpha = Math.min(1, Math.max(0.08, normVal / 100));
                                            const cellBg = isNa
                                              ? '#f8fafc'
                                              : isDiagonal
                                              ? `rgba(22, 163, 74, ${bgAlpha})`
                                              : normVal > 0
                                              ? `rgba(220, 38, 38, ${bgAlpha * 0.5})`
                                              : '#ffffff';

                                            return (
                                              <td
                                                key={colIdx}
                                                style={{
                                                  background: cellBg,
                                                  fontWeight: isDiagonal ? 700 : 400,
                                                  color: isDiagonal && bgAlpha > 0.5 && !isNa ? '#ffffff' : '#0f172a',
                                                  padding: '12px 14px',
                                                }}
                                                className="mono"
                                              >
                                                {cmMode === 'norm' ? (isNa ? 'N/A' : `${normVal.toFixed(1)}%`) : countVal}
                                              </td>
                                            );
                                          })}
                                        </tr>
                                      );
                                    })}
                                  </tbody>
                                </table>
                              </div>
                            </div>

                            {perClass && Object.keys(perClass).length > 0 && (
                              <div style={{ maxWidth: 560, margin: '16px auto 0' }}>
                                <div style={{ fontSize: 13, fontWeight: 700, color: '#334155', marginBottom: 6 }}>
                                  Chỉ số phân loại theo từng lớp — Nhánh {selectedBranchView}
                                </div>
                                <div className="table-wrap">
                                  <table className="data-table">
                                    <thead>
                                      <tr>
                                        <th>Lớp điều chế</th>
                                        <th>Precision</th>
                                        <th>Recall</th>
                                        <th>F1-score</th>
                                        <th>Số mẫu</th>
                                      </tr>
                                    </thead>
                                    <tbody>
                                      {runDetail.class_names?.map((cName) => {
                                        const cStat = perClass[cName];
                                        if (!cStat) return null;
                                        return (
                                          <tr key={cName}>
                                            <td style={{ fontWeight: 700 }}>{cName}</td>
                                            <td className="mono">{(cStat.precision * 100).toFixed(2)}%</td>
                                            <td className="mono">{(cStat.recall * 100).toFixed(2)}%</td>
                                            <td className="mono" style={{ fontWeight: 600 }}>{cStat.f1.toFixed(4)}</td>
                                            <td className="mono">{cStat.support}</td>
                                          </tr>
                                        );
                                      })}
                                    </tbody>
                                  </table>
                                </div>
                              </div>
                            )}
                          </div>
                        ) : (
                          <div style={{ padding: '24px 12px', textAlign: 'center', color: '#64748b' }}>
                            Chưa có ma trận nhầm lẫn cho Nhánh {selectedBranchView}.
                          </div>
                        )}
                      </div>
                    );
                  })()}
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* ========================================================================= */}
      {/* KHU VỰC 3: SO SÁNH BỘ THU (KHÔNG CNN VS CÓ CNN)                           */}
      {/* ========================================================================= */}
      {singleDataset && activeArea === 'compare' && (
        <div>
          <div className="card">
            <div className="card-header">
              <h2 className="card-title">So sánh Bộ thu: Không có CNN vs Có CNN</h2>
            </div>

            <div className="grid-3" style={{ marginBottom: 12 }}>
              <div className="form-group">
                <label className="form-label">Nguồn khung</label>
                <div style={{ display: 'flex', gap: 12, marginTop: 6 }}>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 13, cursor: 'pointer' }}>
                    <input
                      type="radio"
                      name="source_mode"
                      checked={compareSourceMode === 'simulate'}
                      onChange={() => setCompareSourceMode('simulate')}
                    />
                    Mô phỏng mới
                  </label>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 13, cursor: 'pointer' }}>
                    <input
                      type="radio"
                      name="source_mode"
                      checked={compareSourceMode === 'dataset'}
                      onChange={() => setCompareSourceMode('dataset')}
                    />
                    Từ dataset
                  </label>
                </div>
              </div>

              {compareSourceMode === 'simulate' ? (
                <>
                  <div className="form-group">
                    <label className="form-label">Điều chế phát</label>
                    <select
                      className="form-select"
                      value={compareModType}
                      onChange={(e) => setCompareModType(e.target.value)}
                    >
                      <option value="QPSK">QPSK</option>
                      <option value="16QAM">16QAM</option>
                      <option value="64QAM">64QAM</option>
                    </select>
                  </div>

                  <div className="form-group">
                    <label className="form-label">Kênh · SNR (dB) · Seed</label>
                    <div style={{ display: 'flex', gap: 6 }}>
                      <select
                        className="form-select"
                        value={compareChannelType}
                        onChange={(e) => setCompareChannelType(e.target.value)}
                        style={{ flex: 1.2 }}
                      >
                        <option value="awgn">AWGN</option>
                        <option value="rayleigh">Rayleigh</option>
                      </select>
                      <input
                        type="number"
                        className="form-input mono"
                        value={compareSnrDb}
                        onChange={(e) => setCompareSnrDb(Number(e.target.value))}
                        style={{ flex: 0.9 }}
                        title="SNR (dB)"
                      />
                      <input
                        type="number"
                        className="form-input mono"
                        value={compareSeed}
                        onChange={(e) => setCompareSeed(Number(e.target.value))}
                        style={{ flex: 1 }}
                        title="Seed ngẫu nhiên của khung mô phỏng"
                      />
                    </div>
                  </div>
                </>
              ) : (
                <>
                  <div className="form-group">
                    <label className="form-label">Dataset (.npz)</label>
                    <select
                      className="form-select"
                      value={selectedDatasetId}
                      onChange={(e) => setSelectedDatasetId(e.target.value)}
                    >
                      {datasets.map((ds) => (
                        <option key={ds.dataset_id} value={ds.dataset_id}>
                          {ds.name}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="form-group">
                    <label className="form-label">Frame ID</label>
                    <input
                      type="number"
                      className="form-input mono"
                      value={compareFrameId}
                      onChange={(e) => setCompareFrameId(Number(e.target.value))}
                      min={1}
                    />
                  </div>
                </>
              )}
            </div>

            <div className="grid-3" style={{ alignItems: 'flex-end', borderTop: '1px solid #e2e8f0', paddingTop: 12 }}>
              <div className="form-group" style={{ marginBottom: 0 }}>
                <label className="form-label">Mô hình CNN</label>
                <select
                  className="form-select"
                  value={selectedRunId}
                  onChange={(e) => selectRun(e.target.value)}
                >
                  {cnnRuns.map((r) => (
                    <option key={r.run_id} value={r.run_id}>
                      {r.title}
                    </option>
                  ))}
                </select>
              </div>

              <div style={{ display: 'flex', gap: 8 }}>
                {renderSeedSelector(true)}
                <div className="form-group" style={{ marginBottom: 0, flex: 1 }}>
                  <label className="form-label">Nhánh</label>
                  <select className="form-select" value={compareBranch} onChange={(event) => setCompareBranch(event.target.value)}>
                    {['A', 'B', 'C'].map((b) => (
                      <option key={b} value={b} disabled={!!runDetail && !runDetail.branch_details[b]}>
                        {b}{runDetail && !runDetail.branch_details[b] ? ' (chưa có checkpoint)' : ''}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div style={{ display: 'flex', gap: 8, alignItems: 'flex-end' }}>
                <div className="form-group" style={{ marginBottom: 0, flex: 1 }}>
                  <label className="form-label">Giả định bộ thu cũ</label>
                  <select
                    className="form-select"
                    value={compareAssumedMod}
                    onChange={(e) => setCompareAssumedMod(e.target.value)}
                  >
                    <option value="QPSK">QPSK</option>
                    <option value="16QAM">16QAM</option>
                    <option value="64QAM">64QAM</option>
                  </select>
                </div>

                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={handleRunReceiverCompare}
                  disabled={compareLoading || loadingRunDetail || !selectedRunId || !runDetail}
                  style={{ height: 38, whiteSpace: 'nowrap' }}
                >
                  {compareLoading ? 'Đang chạy...' : 'So sánh'}
                </button>
              </div>
            </div>

            {compareError && (
              <div className="banner banner-error" style={{ marginTop: 12, marginBottom: 0 }}>
                <span>{compareError}</span>
              </div>
            )}
          </div>

          {compareResult && (
            <div>
              <div className="banner banner-info" style={{ marginTop: 14 }}>
                <span>
                  Khung phát: <strong className="mono">{compareResult.frame_info.true_modulation}</strong> · Kênh <strong className="mono">{compareResult.frame_info.channel_type.toUpperCase()}</strong> · SNR <strong className="mono">{compareResult.frame_info.snr_db} dB</strong>
                </span>
              </div>

              <div className="grid-2">
                {/* Column 1: Without CNN */}
                <div className="card" style={{ borderTop: '4px solid #64748b' }}>
                  <div className="card-header">
                    <h3 className="card-title" style={{ color: '#334155' }}>
                      1. Không có CNN (Truyền thống)
                    </h3>
                    <span className={`status-badge ${compareResult.traditional_receiver.is_assumed_correct ? 'status-pass' : 'status-fail'}`}>
                      {compareResult.traditional_receiver.is_assumed_correct ? 'Khớp giả định' : 'Sai giả định'}
                    </span>
                  </div>

                  <div className="grid-3" style={{ marginBottom: 12 }}>
                    <div className="kpi-box">
                      <div className="kpi-label">BER</div>
                      <div
                        className="kpi-value mono"
                        style={{
                          color:
                            compareResult.traditional_receiver.ber === null
                              ? '#64748b'
                              : compareResult.traditional_receiver.ber > 0.05
                              ? '#dc2626'
                              : '#16a34a',
                        }}
                      >
                        {compareResult.traditional_receiver.ber !== null
                          ? compareResult.traditional_receiver.ber.toFixed(4)
                          : 'N/A'}
                      </div>
                    </div>

                    <div className="kpi-box">
                      <div className="kpi-label">EVM Nhánh B</div>
                      <div className="kpi-value mono">
                        {(compareResult.traditional_receiver.evm_b_pct?.toFixed(1) ?? 'N/A')}%
                      </div>
                    </div>

                    <div className="kpi-box">
                      <div className="kpi-label">EVM Nhánh C</div>
                      <div className="kpi-value mono">
                        {(compareResult.traditional_receiver.evm_c_pct?.toFixed(1) ?? 'N/A')}%
                      </div>
                    </div>
                  </div>

                  <div style={{ display: 'flex', gap: 6, marginBottom: 8 }}>
                    <button
                      type="button"
                      className={`btn btn-sm ${constellationTab === 'C' ? 'btn-primary' : ''}`}
                      onClick={() => setConstellationTab('C')}
                    >
                      Nhánh C (Sau ZF)
                    </button>
                    <button
                      type="button"
                      className={`btn btn-sm ${constellationTab === 'B' ? 'btn-primary' : ''}`}
                      onClick={() => setConstellationTab('B')}
                    >
                      Nhánh B (Sau FFT)
                    </button>
                  </div>

                  <PlotView
                    title={`Chòm sao Nhánh ${constellationTab}`}
                    data={[
                      {
                        x:
                          constellationTab === 'C'
                            ? compareResult.traditional_receiver.constellation_C.i
                            : compareResult.traditional_receiver.constellation_B.i,
                        y:
                          constellationTab === 'C'
                            ? compareResult.traditional_receiver.constellation_C.q
                            : compareResult.traditional_receiver.constellation_B.q,
                        type: 'scatter',
                        mode: 'markers',
                        marker: {
                          size: 5,
                          color: constellationTab === 'C' ? '#7c3aed' : '#ea580c',
                        },
                        name: `Nhánh ${constellationTab}`,
                      },
                    ]}
                    height={260}
                    equalAspect={true}
                    layout={{
                      xaxis: { title: 'I' },
                      yaxis: { title: 'Q' },
                    }}
                  />
                </div>

                {/* Column 2: With CNN */}
                <div className="card" style={{ borderTop: '4px solid #7c3aed' }}>
                  <div className="card-header">
                    <h3 className="card-title" style={{ color: '#5b21b6' }}>
                      2. Có CNN (Tự nhận dạng)
                    </h3>
                    <span className={`status-badge ${compareResult.cnn_receiver.is_correct ? 'status-pass' : 'status-warn'}`}>
                      {compareResult.cnn_receiver.is_correct ? 'Đúng điều chế' : 'Nhận dạng nhầm'}
                    </span>
                  </div>

                  <div className="grid-3" style={{ marginBottom: 12 }}>
                    <div className="kpi-box">
                      <div className="kpi-label">Dự đoán CNN</div>
                      <div className="kpi-value mono" style={{ color: '#7c3aed', fontSize: 20 }}>
                        {compareResult.cnn_receiver.predicted_modulation}
                      </div>
                      <div className="kpi-sub">
                        <strong className="mono">{compareResult.cnn_receiver.confidence_pct.toFixed(1)}%</strong>
                      </div>
                    </div>

                    <div className="kpi-box">
                      <div className="kpi-label">BER sau CNN</div>
                      <div
                        className="kpi-value mono"
                        style={{
                          color:
                            compareResult.cnn_receiver.ber_after_cnn === null
                              ? '#64748b'
                              : compareResult.cnn_receiver.ber_after_cnn > 0.05
                              ? '#dc2626'
                              : '#16a34a',
                        }}
                      >
                        {compareResult.cnn_receiver.ber_after_cnn !== null
                          ? compareResult.cnn_receiver.ber_after_cnn.toFixed(4)
                          : 'N/A'}
                      </div>
                    </div>

                    <div className="kpi-box">
                      <div className="kpi-label">Suy luận (Nhánh {compareResult.cnn_receiver.evaluated_branch})</div>
                      <div className="kpi-value mono">
                        {compareResult.cnn_receiver.inference_time_ms.toFixed(2)} ms
                      </div>
                    </div>
                  </div>

                  <PlotView
                    title="Xác suất Softmax (%)"
                    data={[
                      {
                        x: Object.keys(compareResult.cnn_receiver.probabilities || {}),
                        y: Object.values(compareResult.cnn_receiver.probabilities || {}).map(
                          (v) => (v as number) * 100
                        ),
                        type: 'bar',
                        marker: {
                          color: Object.keys(compareResult.cnn_receiver.probabilities || {}).map(
                            (m) =>
                              m === compareResult.cnn_receiver.predicted_modulation
                                ? '#7c3aed'
                                : '#cbd5e1'
                          ),
                        },
                      },
                    ]}
                    height={200}
                    layout={{
                      xaxis: { title: 'Lớp' },
                      yaxis: { title: 'Xác suất (%)', range: [0, 105] },
                    }}
                  />

                  <div style={{ marginTop: 10 }}>
                    <div className="table-wrap">
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>Nhánh</th>
                            <th>Dự đoán</th>
                            <th>Độ tự tin</th>
                            <th>Kết quả</th>
                          </tr>
                        </thead>
                        <tbody>
                          {(['A', 'B', 'C'] as const).map((bKey) => {
                            const p = compareResult.cnn_receiver.branch_predictions?.[bKey];
                            if (!p) return null;
                            return (
                              <tr key={bKey}>
                                <td style={{ fontWeight: 700 }}>Nhánh {bKey}</td>
                                <td className="mono" style={{ fontWeight: 700 }}>{p.predicted_mod || 'N/A'}</td>
                                <td className="mono">{p.confidence_pct ? `${p.confidence_pct.toFixed(1)}%` : 'N/A'}</td>
                                <td>
                                  {p.error ? (
                                    <span className="status-badge" style={{ background: '#f1f5f9', color: '#475569' }} title={p.error}>
                                      Chưa có mô hình
                                    </span>
                                  ) : (
                                    <span className={`status-badge ${p.is_correct ? 'status-pass' : 'status-warn'}`}>
                                      {p.is_correct ? 'ĐÚNG' : 'SAI'}
                                    </span>
                                  )}
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
