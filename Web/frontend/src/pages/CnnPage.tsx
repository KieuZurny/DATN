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
import type {
  CNNReadinessStatus,
  CNNReceiverCompareRequest,
  CNNReceiverCompareResponse,
  CNNRunDetail,
  CNNRunSummary,
  DatasetRecord,
  JobRecord,
} from '../types/api';

interface CnnPageProps {
  datasets: DatasetRecord[];
  initialReadiness: CNNReadinessStatus | null;
}

export const CnnPage: React.FC<CnnPageProps> = ({ datasets, initialReadiness }) => {
  // Navigation tabs for the 3 main areas
  const [activeArea, setActiveArea] = useState<'dataset' | 'train' | 'compare'>('train');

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

  // Area 3 (Receiver Compare) State
  const [compareSourceMode, setCompareSourceMode] = useState<'simulate' | 'dataset'>('simulate');
  const [compareFrameId, setCompareFrameId] = useState<number>(1);
  const [compareModType, setCompareModType] = useState<string>('16QAM');
  const [compareChannelType, setCompareChannelType] = useState<string>('rayleigh');
  const [compareSnrDb, setCompareSnrDb] = useState<number>(15);
  const [compareSeed] = useState<number>(2026);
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

  const renderSeedSelector = () => runDetail && (
    <div className="form-group">
      <label className="form-label">Seed của checkpoint</label>
      <select className="form-select" value={selectedRunSeed ?? runDetail.training_seed ?? ''}
        onChange={(event) => { setSelectedRunSeed(Number(event.target.value)); setCompareResult(null); }}>
        {runDetail.available_seeds.map((seed) => <option key={seed} value={seed}>{seed}</option>)}
      </select>
    </div>
  );

  // Initialize selected dataset
  useEffect(() => {
    if (!selectedDatasetId && datasets.length > 0) {
      setSelectedDatasetId(datasets[0].dataset_id);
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
    setJobError(null);
    try {
      const payload = {
        run_id: selectedRunId || null,
        dataset_id: selectedDatasetId || null,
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
              if (currentRun?.run_id) {
                selectRun(currentRun.run_id);
              }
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
        dataset_id: compareSourceMode === 'dataset' ? selectedDatasetId : undefined,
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

    let snrValues: number[] = [];

    ['A', 'B', 'C'].forEach((br) => {
      const brData = curveSource?.[br];
      if (brData && Object.keys(brData).length > 0) {
        const sortedSnrs = Object.keys(brData)
          .map(Number)
          .sort((a, b) => a - b);
        snrValues = sortedSnrs;
        const accuracies = sortedSnrs.map((s) => {
          const val = brData[String(s)];
          return val !== null && val !== undefined ? Number(val) * 100 : null;
        });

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

    // Add Random Guess Baseline (33.33%)
    if (snrValues.length > 0) {
      traces.push({
        x: [snrValues[0], snrValues[snrValues.length - 1]],
        y: [33.33, 33.33],
        type: 'scatter',
        mode: 'lines',
        name: 'Đoán ngẫu nhiên (33.3%)',
        line: { color: '#94a3b8', width: 1.8, dash: 'dot' },
      });
    }

    return traces;
  }, [runDetail, snrFilterChannel]);

  return (
    <div>
      {/* 3 Main Functional Navigation Tabs */}
      <div className="sub-tabs" style={{ marginBottom: 16 }}>
        <button
          type="button"
          className={`sub-tab-btn ${activeArea === 'dataset' ? 'active' : ''}`}
          onClick={() => setActiveArea('dataset')}
        >
          Khu vực 1: Tập dữ liệu .npz & Bảng phân tách Split
        </button>
        <button
          type="button"
          className={`sub-tab-btn ${activeArea === 'train' ? 'active' : ''}`}
          onClick={() => setActiveArea('train')}
        >
          Khu vực 2: Huấn luyện & Đánh giá CNN (Nhánh A / B / C)
        </button>
        <button
          type="button"
          className={`sub-tab-btn ${activeArea === 'compare' ? 'active' : ''}`}
          onClick={() => setActiveArea('compare')}
        >
          Khu vực 3: Đối chiếu Hai Luồng Thu (Blind Receiver Demo)
        </button>
      </div>

      {/* ========================================================================= */}
      {/* KHU VỰC 1: TẬP DỮ LIỆU .NPZ & KIỂM TRA PHÂN TÁCH TRAIN / VAL / TEST        */}
      {/* ========================================================================= */}
      {activeArea === 'dataset' && (
        <div>
          <div className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Khu vực 1: Tập dữ liệu .npz & Phân tách Train / Val / Test</h2>
                <p className="card-subtitle">
                  Kiểm tra tính toàn vẹn của tensor 3 nhánh A / B / C, kích thước cửa sổ phân loại và tỷ lệ chia tập độc lập
                </p>
              </div>
              <span
                className={`status-badge ${
                  splitCounts.test > 0 ? 'status-pass' : 'status-warn'
                }`}
              >
                {splitCounts.test > 0 ? 'Đầy đủ 3 tập dữ liệu' : 'Thiếu tập Test độc lập'}
              </span>
            </div>

            <div className="grid-2" style={{ alignItems: 'center', marginBottom: 16 }}>
              <div className="form-group" style={{ marginBottom: 0 }}>
                <label className="form-label">Chọn bộ dữ liệu .npz cần kiểm tra</label>
                <select
                  className="form-select"
                  value={selectedDatasetId}
                  onChange={(e) => setSelectedDatasetId(e.target.value)}
                >
                  <option value="">-- Chọn bộ dữ liệu --</option>
                  {datasets.map((ds) => (
                    <option key={ds.dataset_id} value={ds.dataset_id}>
                      {ds.name} ({ds.total_samples?.toLocaleString('vi-VN')} khung)
                    </option>
                  ))}
                </select>
              </div>

              {selectedDataset && (
                <div style={{ fontSize: 13, color: '#475569', background: '#f8fafc', padding: '8px 12px', borderRadius: 6, border: '1px solid #e2e8f0' }}>
                  <strong>Đường dẫn lưu trữ:</strong> <span className="mono">{selectedDataset.npz_path}</span>
                </div>
              )}
            </div>

            {/* Split Breakdown Warning / Guidance */}
            {splitCounts.test === 0 && (
              <div className="banner banner-warn">
                <div>
                  <strong>Cảnh báo phân tách tập Test:</strong> Bộ dữ liệu đang chọn (<code className="mono">{selectedDataset?.name}</code>) có 0 mẫu thuộc tập Test. Bạn vẫn có thể huấn luyện và đánh giá trên tập Validation, nhưng để nghiệm thu đánh giá tổng quát hóa chính thức, vui lòng chọn bộ dữ liệu <code className="mono">cnn_smoke</code> hoặc tạo bộ dữ liệu mới từ tab <strong>Dữ liệu</strong> có phân chia tập Test.
                </div>
              </div>
            )}

            {/* Table of Train / Validation / Test Splits */}
            <div className="table-wrap" style={{ marginBottom: 16 }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Tập dữ liệu</th>
                    <th>Mã split</th>
                    <th>Vai trò khoa học trong mô hình CNN</th>
                    <th>Số khung</th>
                    <th>Tỷ lệ (%)</th>
                    <th>Trạng thái sẵn sàng</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td style={{ fontWeight: 700, color: '#1e40af' }}>Tập Huấn luyện (Train)</td>
                    <td><span className="mono">0</span></td>
                    <td>Dùng để lan truyền xuôi, tính hàm mất mát Cross-Entropy, lan truyền ngược (Backpropagation) và cập nhật trọng số mạng.</td>
                    <td className="mono" style={{ fontWeight: 700 }}>{splitCounts.train.toLocaleString('vi-VN')}</td>
                    <td className="mono">
                      {totalSplitSamples > 0
                        ? `${((splitCounts.train / totalSplitSamples) * 100).toFixed(1)}%`
                        : '0%'}
                    </td>
                    <td>
                      <span className={`status-badge ${splitCounts.train > 0 ? 'status-pass' : 'status-fail'}`}>
                        {splitCounts.train > 0 ? 'Đầy đủ' : 'Thiếu dữ liệu'}
                      </span>
                    </td>
                  </tr>
                  <tr>
                    <td style={{ fontWeight: 700, color: '#059669' }}>Tập Kiểm định (Validation)</td>
                    <td><span className="mono">1</span></td>
                    <td>Đánh giá sau mỗi epoch; dùng để chọn mô hình tối ưu lưu vào <span className="mono">best.pt</span> và kích hoạt cơ chế Dừng sớm (Early Stopping).</td>
                    <td className="mono" style={{ fontWeight: 700 }}>{splitCounts.val.toLocaleString('vi-VN')}</td>
                    <td className="mono">
                      {totalSplitSamples > 0
                        ? `${((splitCounts.val / totalSplitSamples) * 100).toFixed(1)}%`
                        : '0%'}
                    </td>
                    <td>
                      <span className={`status-badge ${splitCounts.val > 0 ? 'status-pass' : 'status-fail'}`}>
                        {splitCounts.val > 0 ? 'Đầy đủ' : 'Thiếu dữ liệu'}
                      </span>
                    </td>
                  </tr>
                  <tr>
                    <td style={{ fontWeight: 700, color: '#7c3aed' }}>Tập Kiểm thử (Test)</td>
                    <td><span className="mono">2</span></td>
                    <td>Giữ kín hoàn toàn trong quá trình học. Chỉ dùng để đánh giá độ chính xác tổng quát hóa và ma trận nhầm lẫn cuối cùng.</td>
                    <td className="mono" style={{ fontWeight: 700 }}>{splitCounts.test.toLocaleString('vi-VN')}</td>
                    <td className="mono">
                      {totalSplitSamples > 0
                        ? `${((splitCounts.test / totalSplitSamples) * 100).toFixed(1)}%`
                        : '0%'}
                    </td>
                    <td>
                      <span className={`status-badge ${splitCounts.test > 0 ? 'status-pass' : 'status-warn'}`}>
                        {splitCounts.test > 0 ? 'Đầy đủ' : '0 mẫu (Cần bổ sung)'}
                      </span>
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>

            {/* Manifest Details Grid */}
            {manifest && (
              <div className="grid-3" style={{ marginBottom: 16 }}>
                <div className="kpi-box">
                  <div className="kpi-label">Kích thước tensor đầu vào</div>
                  <div className="kpi-value mono">
                    ({manifest.input_shape.join(', ')}) {manifest.dtype}
                  </div>
                  <div className="kpi-sub">2 kênh (I / Q) × {manifest.input_shape[1]} mẫu thời gian</div>
                </div>
                <div className="kpi-box">
                  <div className="kpi-label">Các lớp điều chế mục tiêu</div>
                  <div className="kpi-value" style={{ fontSize: 16 }}>
                    {manifest.modulations.join(', ')}
                  </div>
                  <div className="kpi-sub">Số lớp K = {manifest.modulations.length} (Mốc đoán ngẫu nhiên 33.3%)</div>
                </div>
                <div className="kpi-box">
                  <div className="kpi-label">Điều kiện kênh & SNR</div>
                  <div className="kpi-value" style={{ fontSize: 16 }}>
                    {manifest.channel_types?.join(', ') || 'AWGN, Rayleigh'}
                  </div>
                  <div className="kpi-sub">Dải SNR: {manifest.snrs ? `${manifest.snrs[0]} dB → ${manifest.snrs[manifest.snrs.length - 1]} dB` : 'Đa dạng'}</div>
                </div>
              </div>
            )}

            {/* Checklist items */}
            <div className="card-header" style={{ marginTop: 14 }}>
              <h3 className="card-title" style={{ fontSize: 14.5 }}>Điều kiện sẵn sàng cho mạng CNN</h3>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Tiêu chí kiểm tra</th>
                    <th>Trạng thái</th>
                    <th>Mô tả chi tiết</th>
                  </tr>
                </thead>
                <tbody>
                  {(readiness?.checklist || []).map((item) => (
                    <tr key={item.key}>
                      <td style={{ fontWeight: 600 }}>{item.label}</td>
                      <td>
                        <span className={`status-badge ${item.ready ? 'status-pass' : 'status-warn'}`}>
                          {item.ready ? 'Đã đạt' : 'Chưa đạt'}
                        </span>
                      </td>
                      <td>{item.detail}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div style={{ marginTop: 18, display: 'flex', justifyContent: 'flex-end' }}>
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => setActiveArea('train')}
              >
                Chuyển sang Khu vực 2: Huấn luyện & Đánh giá CNN →
              </button>
            </div>
          </div>
        </div>
      )}

      {/* ========================================================================= */}
      {/* KHU VỰC 2: HUẤN LUYỆN & ĐÁNH GIÁ MẠNG CNN TRÊN 3 NHÁNH A / B / C           */}
      {/* ========================================================================= */}
      {activeArea === 'train' && (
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
                  <div>
                    <h3 className="card-title" style={{ fontSize: 15 }}>Lượt chạy CNN đã lưu</h3>
                    <p className="card-subtitle">Chọn để xem ngay biểu đồ & ma trận đã huấn luyện</p>
                  </div>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={refreshCnnRuns}
                    title="Làm mới danh sách"
                  >
                    Làm mới
                  </button>
                </div>

                <div className="form-group">
                  <label className="form-label">Chọn lượt chạy (Run)</label>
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
                  <div style={{ fontSize: 12.5, color: '#475569', background: '#f8fafc', padding: 10, borderRadius: 6, border: '1px solid #e2e8f0', display: 'grid', gap: 4 }}>
                    <div><strong>Tập dữ liệu:</strong> {runDetail.dataset_name || runDetail.effective_config?.dataset_name || 'N/A'}</div>
                    <div><strong>Đã đánh giá tập:</strong> <span className="mono">{runDetail.split_evaluated}</span></div>
                    <div><strong>Các nhánh có sẵn:</strong> {Object.keys(runDetail.branch_details || {}).join(', ')}</div>
                  </div>
                )}
              </div>

              {/* Training Configuration Card */}
              <div className="card">
                <div className="card-header">
                  <div>
                    <h3 className="card-title" style={{ fontSize: 15 }}>Thiết lập huấn luyện mới</h3>
                    <p className="card-subtitle">Cấu hình mô hình CNN 1D trên 3 nhánh A / B / C</p>
                  </div>
                </div>

                <div className="form-group">
                  <label className="form-label">Bộ dữ liệu đầu vào</label>
                  <select
                    className="form-select"
                    value={selectedDatasetId}
                    onChange={(e) => setSelectedDatasetId(e.target.value)}
                  >
                    {datasets.map((ds) => (
                      <option key={ds.dataset_id} value={ds.dataset_id}>
                        {ds.name} ({ds.total_samples} khung)
                      </option>
                    ))}
                  </select>
                </div>

                <div className="form-group">
                  <label className="form-label">Nhánh tín hiệu đưa vào CNN</label>
                  <select
                    className="form-select"
                    value={branch}
                    onChange={(e) => setBranch(e.target.value as 'A' | 'B' | 'C' | 'ALL')}
                  >
                    <option value="ALL">Cả 3 nhánh (A, B, C) — So sánh công bằng</option>
                    <option value="A">Nhánh A — Sau bỏ CP, trước FFT (Thời gian)</option>
                    <option value="B">Nhánh B — Sau FFT, trước cân bằng (Tần số)</option>
                    <option value="C">Nhánh C — Sau ước lượng LS + cân bằng ZF (Tần số)</option>
                  </select>
                </div>

                <div className="grid-2">
                  <div className="form-group">
                    <label className="form-label">Số Epochs</label>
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
                    <label className="form-label">Patience dừng sớm</label>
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
                  <label className="form-label">Thiết bị tính toán</label>
                  <select
                    className="form-select"
                    value={device}
                    onChange={(e) => setDevice(e.target.value as 'auto' | 'cpu' | 'cuda')}
                  >
                    <option value="auto">Tự động chọn (GPU nếu có, ngược lại CPU)</option>
                    <option value="cpu">Chỉ dùng CPU</option>
                    <option value="cuda">GPU (NVIDIA CUDA)</option>
                  </select>
                </div>

                {/* Collapsible Advanced Options */}
                <CollapsibleSection
                  title="Tùy chọn nâng cao & Kiến trúc CNN"
                  subtitle="Hệ số regularization, optimizer và cấu trúc các lớp mạng"
                  defaultOpen={false}
                >
                  <div style={{ display: 'grid', gap: 10, fontSize: 13 }}>
                    <div className="grid-2">
                      <div className="form-group">
                        <label className="form-label">Seed huấn luyện</label>
                        <input
                          type="number"
                          className="form-input mono"
                          value={trainingSeed}
                          onChange={(e) => setTrainingSeed(Number(e.target.value))}
                        />
                      </div>
                      <div className="form-group">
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

                    <div className="grid-2">
                      <div className="form-group">
                        <label className="form-label">Thuật toán tối ưu</label>
                        <select
                          className="form-select"
                          value={optimizer}
                          disabled
                        >
                          <option value="adam">Adam</option>
                        </select>
                      </div>
                      <div className="form-group">
                        <label className="form-label">Tiêu chí lưu checkpoint</label>
                        <select
                          className="form-select"
                          value={checkpointMetric}
                          disabled
                        >
                          <option value="val_loss">Loss Validation (thấp nhất)</option>
                        </select>
                      </div>
                    </div>

                    <div style={{ background: '#f8fafc', padding: 8, borderRadius: 6, border: '1px solid #cbd5e1', fontSize: 12 }}>
                      <strong>Kiến trúc PyTorch CNN 1D:</strong>
                      <div className="mono" style={{ marginTop: 4, lineHeight: 1.4 }}>
                        • Lớp 1: Conv1d(2 -&gt; 64, k=7, p=3) + ReLU<br />
                        • Lớp 2: Conv1d(64 -&gt; 128, k=5, p=2) + ReLU + AdaptAvgPool1d(1)<br />
                        • FC: Linear(128 -&gt; 64) + ReLU + Dropout(0.3) + Linear(64 -&gt; 3)
                      </div>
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
                    Bắt đầu huấn luyện CNN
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
                      Đánh giá Test (mọi seed)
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
                      <h3 className="card-title">Kết quả phân hệ CNN ({runDetail.run_id})</h3>
                      <p className="card-subtitle">
                        Đánh giá chi tiết trên tập: <strong className="mono">{runDetail.split_evaluated.toUpperCase()}</strong> | Các lớp: {runDetail.class_names?.join(', ')}
                      </p>
                    </div>

                    {/* Branch Pills Indicator */}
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
                      1. Quá trình học (Training Curves)
                    </button>
                    <button
                      type="button"
                      className={`sub-tab-btn ${resultSubTab === 'snr_eval' ? 'active' : ''}`}
                      onClick={() => setResultSubTab('snr_eval')}
                    >
                      2. So sánh A / B / C & Accuracy vs SNR
                    </button>
                    <button
                      type="button"
                      className={`sub-tab-btn ${resultSubTab === 'confusion' ? 'active' : ''}`}
                      onClick={() => setResultSubTab('confusion')}
                    >
                      3. Ma trận nhầm lẫn (Confusion Matrix)
                    </button>
                  </div>

                  {/* ------------------------------------------------------------- */}
                  {/* Sub-tab 1: Training Curves                                    */}
                  {/* ------------------------------------------------------------- */}
                  {resultSubTab === 'curves' && (
                    <div>
                      {/* Branch view toggle for curves */}
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 12, flexWrap: 'wrap', gap: 8 }}>
                        <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                          <span style={{ fontSize: 13, fontWeight: 600 }}>Xem đường cong của nhánh:</span>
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
                                Nhánh {b} {!hasBranch && '(Không có)'}
                              </button>
                            );
                          })}
                        </div>

                        {activeBranchDetail && (
                          <div style={{ fontSize: 12.5, color: '#475569' }}>
                            <strong>Best Epoch:</strong> <span className="mono">{activeBranchDetail.best_epoch ?? 'N/A'}</span> | <strong>Best Val Loss:</strong> <span className="mono">{activeBranchDetail.best_val_loss?.toFixed(4) ?? 'N/A'}</span> | <strong>Best Val Acc:</strong> <span className="mono">{activeBranchDetail.best_val_acc ? `${(activeBranchDetail.best_val_acc * 100).toFixed(1)}%` : 'N/A'}</span>
                          </div>
                        )}
                      </div>

                      {activeBranchDetail && activeBranchDetail.history && activeBranchDetail.history.length > 0 ? (
                        <div>
                          <div className="grid-2">
                            <div>
                              <PlotView
                                title={`Đường cong Hàm mất mát (Loss) — Nhánh ${selectedBranchView}`}
                                data={trainingCurvesData.lossData}
                                height={280}
                                layout={{
                                  xaxis: { title: 'Epoch' },
                                  yaxis: { title: 'Cross-Entropy Loss' },
                                }}
                              />
                            </div>
                            <div>
                              <PlotView
                                title={`Đường cong Độ chính xác (Accuracy %) — Nhánh ${selectedBranchView}`}
                                data={trainingCurvesData.accData}
                                height={280}
                                layout={{
                                  xaxis: { title: 'Epoch' },
                                  yaxis: { title: 'Độ chính xác (%)', range: [0, 105] },
                                }}
                              />
                            </div>
                          </div>

                          {/* Epoch History Table (Collapsible) */}
                          <div style={{ marginTop: 12 }}>
                            <CollapsibleSection
                              title="Bảng số liệu từng vòng lặp (Epochs History)"
                              subtitle="Chi tiết Loss, Accuracy và Learning rate qua từng epoch"
                              defaultOpen={false}
                            >
                              <div className="table-wrap" style={{ maxHeight: 240, overflowY: 'auto' }}>
                                <table className="data-table">
                                  <thead>
                                    <tr>
                                      <th>Epoch</th>
                                      <th>Train Loss</th>
                                      <th>Train Acc (%)</th>
                                      <th>Val Loss</th>
                                      <th>Val Acc (%)</th>
                                      <th>Learning Rate</th>
                                      <th>Thời gian (s)</th>
                                    </tr>
                                  </thead>
                                  <tbody>
                                    {activeBranchDetail.history.map((h) => {
                                      const isBest = h.epoch === activeBranchDetail.best_epoch;
                                      return (
                                        <tr key={h.epoch} style={isBest ? { background: '#f0fdf4', fontWeight: 600 } : {}}>
                                          <td className="mono">
                                            {h.epoch} {isBest && '★ (Best)'}
                                          </td>
                                          <td className="mono">{h.train_loss.toFixed(4)}</td>
                                          <td className="mono">{(h.train_acc * 100).toFixed(2)}%</td>
                                          <td className="mono">{h.val_loss.toFixed(4)}</td>
                                          <td className="mono">{(h.val_acc * 100).toFixed(2)}%</td>
                                          <td className="mono">{h.lr}</td>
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
                          Lượt chạy này không lưu lịch sử epoch chi tiết của Nhánh {selectedBranchView}.
                        </div>
                      )}
                    </div>
                  )}

                  {/* ------------------------------------------------------------- */}
                  {/* Sub-tab 2: Comparative Curves & Accuracy vs SNR               */}
                  {/* ------------------------------------------------------------- */}
                  {resultSubTab === 'snr_eval' && (
                    <div>
                      {/* Metric Summary Cards for Branches A, B, C */}
                      <div className="grid-3" style={{ marginBottom: 14 }}>
                        {(['A', 'B', 'C'] as const).map((b) => {
                          const br = runDetail.branch_details[b];
                          const brClass = `branch-card-${b}`;
                          const brColor = b === 'A' ? '#2563eb' : b === 'B' ? '#ea580c' : '#7c3aed';
                          return (
                            <div key={b} className={`card ${brClass}`} style={{ marginTop: 0 }}>
                              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                                <strong style={{ color: brColor, fontSize: 14 }}>Nhánh {b}</strong>
                                <span className={`branch-pill-${b}`}>
                                  {b === 'A' ? 'Sau CP' : b === 'B' ? 'Sau FFT' : 'Sau ZF'}
                                </span>
                              </div>
                              <div style={{ marginTop: 6 }}>
                                <div style={{ fontSize: 12, color: '#64748b' }}>Overall Accuracy</div>
                                <div className="kpi-value mono" style={{ fontSize: 20 }}>
                                  {br?.metrics?.overall_accuracy !== undefined
                                    ? `${(br.metrics.overall_accuracy * 100).toFixed(1)}%`
                                    : 'N/A'}
                                </div>
                              </div>
                              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, color: '#475569', marginTop: 4 }}>
                                <span>Macro-F1: <strong className="mono">{br?.metrics?.macro_f1?.toFixed(3) ?? 'N/A'}</strong></span>
                                <span>Mẫu: <strong className="mono">{br?.metrics?.total_samples ?? 'N/A'}</strong></span>
                              </div>
                            </div>
                          );
                        })}
                      </div>

                      {/* Filter Controls for SNR Curves */}
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10, flexWrap: 'wrap', gap: 8 }}>
                        <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                          <span style={{ fontSize: 13, fontWeight: 600 }}>Kênh hiển thị:</span>
                          <button
                            type="button"
                            className={`btn btn-sm ${snrFilterChannel === 'overall' ? 'btn-primary' : ''}`}
                            onClick={() => setSnrFilterChannel('overall')}
                          >
                            Tổng hợp (Overall)
                          </button>
                          <button
                            type="button"
                            className={`btn btn-sm ${snrFilterChannel === 'awgn' ? 'btn-primary' : ''}`}
                            onClick={() => setSnrFilterChannel('awgn')}
                          >
                            Kênh AWGN
                          </button>
                          <button
                            type="button"
                            className={`btn btn-sm ${snrFilterChannel === 'rayleigh' ? 'btn-primary' : ''}`}
                            onClick={() => setSnrFilterChannel('rayleigh')}
                          >
                            Kênh Rayleigh (Đa đường)
                          </button>
                        </div>

                        <span style={{ fontSize: 12, color: '#64748b' }}>
                          Mốc ngẫu nhiên (Random guess): <strong className="mono">33.3%</strong>
                        </span>
                      </div>

                      {/* Accuracy vs SNR Plot */}
                      <PlotView
                        title={`Độ chính xác nhận dạng điều chế theo SNR (dB) — ${
                          snrFilterChannel === 'overall'
                            ? 'Tổng hợp mọi kênh'
                            : snrFilterChannel === 'awgn'
                            ? 'Riêng kênh AWGN'
                            : 'Riêng kênh Rayleigh'
                        }`}
                        data={snrCurvesPlotData}
                        height={330}
                        layout={{
                          xaxis: { title: 'Mức SNR (dB)', gridcolor: '#e2e8f0' },
                          yaxis: { title: 'Độ chính xác (%)', range: [0, 105], gridcolor: '#e2e8f0' },
                        }}
                      />

                      {/* Scientific Remark Alert */}
                      <div className="banner banner-info" style={{ marginTop: 12, marginBottom: 0 }}>
                        <div style={{ fontSize: 13 }}>
                          <strong>Nhận xét khoa học:</strong> Nhánh C (sau cân bằng ZF) cho độ chính xác nhận dạng vượt trội ở SNR thấp nhờ đã được loại bỏ méo đa đường của kênh Rayleigh. Nhánh B giữ nguyên phổ tần số nhưng bị ảnh hưởng bởi đáp ứng kênh H(f). Nhánh A (miền thời gian) chịu ảnh hưởng nặng nhất từ méo phân tán trễ.
                        </div>
                      </div>
                    </div>
                  )}

                  {/* ------------------------------------------------------------- */}
                  {/* Sub-tab 3: Confusion Matrix                                   */}
                  {/* ------------------------------------------------------------- */}
                  {resultSubTab === 'confusion' && (
                    <div>
                      {/* Matrix View Options */}
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14, flexWrap: 'wrap', gap: 8 }}>
                        <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                          <span style={{ fontSize: 13, fontWeight: 600 }}>Xem ma trận của:</span>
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
                        </div>

                        <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                          <span style={{ fontSize: 13, fontWeight: 600 }}>Hiển thị theo:</span>
                          <button
                            type="button"
                            className={`btn btn-sm ${cmMode === 'norm' ? 'btn-primary' : ''}`}
                            onClick={() => setCmMode('norm')}
                          >
                            Tỷ lệ chuẩn hóa (%)
                          </button>
                          <button
                            type="button"
                            className={`btn btn-sm ${cmMode === 'counts' ? 'btn-primary' : ''}`}
                            onClick={() => setCmMode('counts')}
                          >
                            Số lượng mẫu (Count)
                          </button>
                        </div>
                      </div>

                      {/* Confusion Matrix Table Display */}
                      {activeBranchDetail && (activeBranchDetail.confusion_matrix_raw || activeBranchDetail.confusion_matrix_norm) ? (
                        <div style={{ maxWidth: 520, margin: '0 auto' }}>
                          <div style={{ textAlign: 'center', fontSize: 13, fontWeight: 700, color: '#334155', marginBottom: 6 }}>
                            Lớp dự đoán của CNN (Predicted) →
                          </div>
                          <div className="table-wrap">
                            <table className="data-table" style={{ textAlign: 'center' }}>
                              <thead>
                                <tr>
                                  <th style={{ width: 130 }}>Thực tế (True) ↓</th>
                                  {runDetail.class_names?.map((cName) => (
                                    <th key={cName} style={{ textAlign: 'center', fontWeight: 700 }}>
                                      {cName}
                                    </th>
                                  ))}
                                </tr>
                              </thead>
                              <tbody>
                                {runDetail.class_names?.map((trueName, rowIdx) => {
                                  const rawRow = activeBranchDetail.confusion_matrix_raw?.[rowIdx] || [];
                                  const normRow = activeBranchDetail.confusion_matrix_norm?.[rowIdx] || [];
                                  return (
                                    <tr key={trueName}>
                                      <td style={{ fontWeight: 700, textAlign: 'left', background: '#f8fafc' }}>
                                        {trueName}
                                      </td>
                                      {runDetail.class_names?.map((_, colIdx) => {
                                        const countVal = rawRow[colIdx] ?? 0;
                                        const normVal = (normRow[colIdx] ?? 0) * 100;
                                        const isDiagonal = rowIdx === colIdx;
                                        const bgAlpha = Math.min(1, Math.max(0.08, normVal / 100));
                                        const cellBg = isDiagonal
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
                                              color: isDiagonal && bgAlpha > 0.5 ? '#ffffff' : '#0f172a',
                                              padding: '12px 14px',
                                            }}
                                            className="mono"
                                          >
                                            {cmMode === 'norm' ? `${normVal.toFixed(1)}%` : countVal}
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
                      ) : (
                        <div style={{ padding: '24px 12px', textAlign: 'center', color: '#64748b' }}>
                          Chưa có dữ liệu ma trận nhầm lẫn cho Nhánh {selectedBranchView}.
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* ========================================================================= */}
      {/* KHU VỰC 3: ĐỐI CHIẾU "KHÔNG CÓ CNN" VS "CÓ CNN PHÍA THU" (BLIND RECEIVER)  */}
      {/* ========================================================================= */}
      {activeArea === 'compare' && (
        <div>
          {/* Controls Card */}
          <div className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Khu vực 3: Đối chiếu "Bộ thu KHÔNG CÓ CNN" vs "Bộ thu CÓ CNN phía thu"</h2>
                <p className="card-subtitle">
                  Nhận dạng điều chế từ I/Q; BER chỉ hiển thị khi có dữ liệu đối chiếu phù hợp.
                </p>
              </div>
            </div>

            <div className="grid-3" style={{ marginBottom: 12 }}>
              {/* Source Mode */}
              <div className="form-group">
                <label className="form-label">Nguồn khung tín hiệu đầu vào</label>
                <div style={{ display: 'flex', gap: 10, marginTop: 6 }}>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 13, cursor: 'pointer' }}>
                    <input
                      type="radio"
                      name="source_mode"
                      checked={compareSourceMode === 'simulate'}
                      onChange={() => setCompareSourceMode('simulate')}
                    />
                    Mô phỏng khung mới
                  </label>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 13, cursor: 'pointer' }}>
                    <input
                      type="radio"
                      name="source_mode"
                      checked={compareSourceMode === 'dataset'}
                      onChange={() => setCompareSourceMode('dataset')}
                    />
                    Lấy khung từ dataset (.npz)
                  </label>
                </div>
              </div>

              {/* Simulation params or Dataset Picker */}
              {compareSourceMode === 'simulate' ? (
                <>
                  <div className="form-group">
                    <label className="form-label">Điều chế phát thực tế (y)</label>
                    <select
                      className="form-select"
                      value={compareModType}
                      onChange={(e) => setCompareModType(e.target.value)}
                    >
                      <option value="QPSK">QPSK (2 bit/ký hiệu)</option>
                      <option value="16QAM">16QAM (4 bit/ký hiệu)</option>
                      <option value="64QAM">64QAM (6 bit/ký hiệu)</option>
                    </select>
                  </div>

                  <div className="form-group">
                    <label className="form-label">Kênh & Mức SNR</label>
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
                        style={{ flex: 1 }}
                        title="SNR (dB)"
                      />
                    </div>
                  </div>
                </>
              ) : (
                <>
                  <div className="form-group">
                    <label className="form-label">Chọn bộ dữ liệu .npz</label>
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
                    <label className="form-label">Chỉ số khung (Frame ID)</label>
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
                <label className="form-label">Chọn mô hình CNN đã huấn luyện</label>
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

              <div className="form-group" style={{ marginBottom: 0 }}>
                {renderSeedSelector()}
                <label className="form-label">Nhánh checkpoint</label>
                <select className="form-select" value={compareBranch} onChange={(event) => setCompareBranch(event.target.value)}>
                  {['A', 'B', 'C'].map((branch) => <option key={branch} value={branch}>{branch}</option>)}
                </select>
              </div>
              <div className="form-group" style={{ marginBottom: 0 }}>
                <label className="form-label">Giả định của máy thu truyền thống</label>
                <select
                  className="form-select"
                  value={compareAssumedMod}
                  onChange={(e) => setCompareAssumedMod(e.target.value)}
                >
                  <option value="QPSK">Giả định QPSK</option>
                  <option value="16QAM">Giả định 16QAM</option>
                  <option value="64QAM">Giả định 64QAM</option>
                </select>
              </div>

              <button
                type="button"
                className="btn btn-primary"
                onClick={handleRunReceiverCompare}
                disabled={compareLoading || loadingRunDetail || !selectedRunId || !runDetail}
                style={{ height: 38 }}
              >
                {compareLoading ? 'Đang phân tích...' : 'Chạy so sánh hai luồng thu'}
              </button>
            </div>

            {compareError && (
              <div className="banner banner-error" style={{ marginTop: 12, marginBottom: 0 }}>
                <span>{compareError}</span>
              </div>
            )}
          </div>

          {/* Comparison Side-by-Side Display */}
          {compareResult && (
            <div>
              {/* Frame Info Summary Banner */}
              <div className="banner banner-info" style={{ marginTop: 16 }}>
                <div>
                  <strong>Khung phát:</strong> Điều chế thật $y =$ <strong className="mono">{compareResult.frame_info.true_modulation}</strong> | Kênh: <strong className="mono">{compareResult.frame_info.channel_type.toUpperCase()}</strong> | SNR: <strong className="mono">{compareResult.frame_info.snr_db} dB</strong> | Nguồn: <span className="mono">{compareResult.frame_info.source_mode}</span>
                </div>
              </div>

              <div className="grid-2">
                {/* Column 1: Traditional Receiver (Without CNN) */}
                <div className="card" style={{ borderTop: '4px solid #64748b' }}>
                  <div className="card-header">
                    <div>
                      <h3 className="card-title" style={{ color: '#334155' }}>
                        1. Máy thu Truyền thống (KHÔNG CÓ CNN)
                      </h3>
                      <p className="card-subtitle">
                        Phải cấu hình tĩnh hoặc phụ thuộc vào bản tin báo hiệu điều khiển
                      </p>
                    </div>
                    <span
                      className={`status-badge ${
                        compareResult.traditional_receiver.is_assumed_correct
                          ? 'status-pass'
                          : 'status-fail'
                      }`}
                    >
                      {compareResult.traditional_receiver.is_assumed_correct
                        ? 'Khớp giả định điều chế'
                        : 'SAI lệch giả định điều chế'}
                    </span>
                  </div>

                  {/* Physical Metrics Grid */}
                  <div className="grid-3" style={{ marginBottom: 12 }}>
                    <div className="kpi-box">
                      <div className="kpi-label">BER giải điều chế</div>
                      <div
                        className="kpi-value mono"
                        style={{
                          color:
                            compareResult.traditional_receiver.ber === null ? '#64748b' :
                            compareResult.traditional_receiver.ber > 0.05
                              ? '#dc2626'
                              : '#16a34a',
                        }}
                      >
                        {compareResult.traditional_receiver.ber !== null
                          ? compareResult.traditional_receiver.ber.toFixed(4)
                          : 'N/A'}
                      </div>
                      <div className="kpi-sub">
                        {compareResult.traditional_receiver.is_assumed_correct
                          ? 'Biết đúng điều chế'
                          : 'Giả định điều chế khác nhãn phát'}
                      </div>
                    </div>

                    <div className="kpi-box">
                      <div className="kpi-label">EVM Nhánh B</div>
                      <div className="kpi-value mono">
                        {(compareResult.traditional_receiver.evm_b_pct?.toFixed(1) ?? 'N/A')}%
                      </div>
                      <div className="kpi-sub">Sau FFT (trước cân bằng)</div>
                    </div>

                    <div className="kpi-box">
                      <div className="kpi-label">EVM Nhánh C</div>
                      <div className="kpi-value mono">
                        {(compareResult.traditional_receiver.evm_c_pct?.toFixed(1) ?? 'N/A')}%
                      </div>
                      <div className="kpi-sub">Sau ước lượng LS + ZF</div>
                    </div>
                  </div>

                  {/* Constellation Toggle & Plot */}
                  <div style={{ display: 'flex', gap: 6, marginBottom: 8 }}>
                    <button
                      type="button"
                      className={`btn btn-sm ${constellationTab === 'C' ? 'btn-primary' : ''}`}
                      onClick={() => setConstellationTab('C')}
                    >
                      Chòm sao Nhánh C (Sau ZF)
                    </button>
                    <button
                      type="button"
                      className={`btn btn-sm ${constellationTab === 'B' ? 'btn-primary' : ''}`}
                      onClick={() => setConstellationTab('B')}
                    >
                      Chòm sao Nhánh B (Trước cân bằng)
                    </button>
                  </div>

                  <PlotView
                    title={`Chòm sao I/Q Nhánh ${constellationTab} (Bộ thu OFDM)`}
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
                        name: `Ký hiệu Nhánh ${constellationTab}`,
                      },
                    ]}
                    height={260}
                    equalAspect={true}
                    layout={{
                      xaxis: { title: 'Đồng pha (In-Phase I)' },
                      yaxis: { title: 'Vuông pha (Quadrature Q)' },
                    }}
                  />

                  <div style={{ fontSize: 12.5, color: '#475569', marginTop: 10, background: '#f8fafc', padding: 8, borderRadius: 6 }}>
                    {compareResult.traditional_receiver.note}
                  </div>
                </div>

                {/* Column 2: Intelligent Blind Receiver (With CNN) */}
                <div className="card" style={{ borderTop: '4px solid #7c3aed' }}>
                  <div className="card-header">
                    <div>
                      <h3 className="card-title" style={{ color: '#5b21b6' }}>
                        2. Máy thu Thông minh (CÓ CNN PHÍA THU)
                      </h3>
                      <p className="card-subtitle">
                        Máy thu mù (Blind Receiver): Tự nhận dạng từ vector I/Q (2, 128)
                      </p>
                    </div>
                    <span
                      className={`status-badge ${
                        compareResult.cnn_receiver.is_correct ? 'status-pass' : 'status-warn'
                      }`}
                    >
                      {compareResult.cnn_receiver.is_correct
                        ? 'Nhận dạng ĐÚNG điều chế'
                        : 'Nhận dạng nhầm'}
                    </span>
                  </div>

                  {/* CNN Predictions Metric Cards */}
                  <div className="grid-3" style={{ marginBottom: 12 }}>
                    <div className="kpi-box">
                      <div className="kpi-label">Dự đoán của CNN (ŷ)</div>
                      <div className="kpi-value mono" style={{ color: '#7c3aed', fontSize: 22 }}>
                        {compareResult.cnn_receiver.predicted_modulation}
                      </div>
                      <div className="kpi-sub">
                        Độ tự tin: <strong className="mono">{compareResult.cnn_receiver.confidence_pct.toFixed(1)}%</strong>
                      </div>
                    </div>

                    <div className="kpi-box">
                      <div className="kpi-label">BER sau khôi phục</div>
                      <div
                        className="kpi-value mono"
                        style={{
                          color:
                            compareResult.cnn_receiver.ber_after_cnn === null ? '#64748b' :
                            compareResult.cnn_receiver.ber_after_cnn > 0.05
                              ? '#dc2626'
                              : '#16a34a',
                        }}
                      >
                        {compareResult.cnn_receiver.ber_after_cnn !== null
                          ? compareResult.cnn_receiver.ber_after_cnn.toFixed(4)
                          : 'N/A'}
                      </div>
                      <div className="kpi-sub">
                        {compareResult.cnn_receiver.is_correct
                          ? 'Nhận dạng đúng điều chế'
                          : 'Lệch điều chế'}
                      </div>
                    </div>

                    <div className="kpi-box">
                      <div className="kpi-label">Thời gian suy luận</div>
                      <div className="kpi-value mono">
                        {compareResult.cnn_receiver.inference_time_ms.toFixed(2)} ms
                      </div>
                      <div className="kpi-sub">Đánh giá trên Nhánh {compareResult.cnn_receiver.evaluated_branch}</div>
                    </div>
                  </div>

                  {/* Softmax Probability Bar Chart */}
                  <PlotView
                    title="Phân bố Xác suất Softmax của các lớp điều chế (%)"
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
                    height={210}
                    layout={{
                      xaxis: { title: 'Kiểu điều chế' },
                      yaxis: { title: 'Xác suất (%)', range: [0, 105] },
                    }}
                  />

                  {/* Comparison across Branches A, B, C */}
                  <div style={{ marginTop: 10 }}>
                    <div style={{ fontSize: 13, fontWeight: 700, color: '#334155', marginBottom: 4 }}>
                      Đối chiếu dự đoán của cả 3 nhánh A / B / C trên khung này:
                    </div>
                    <div className="table-wrap">
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>Nhánh</th>
                            <th>Mô tả vị trí</th>
                            <th>Dự đoán ŷ</th>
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
                                <td>{bKey === 'A' ? 'Sau bỏ CP' : bKey === 'B' ? 'Sau FFT' : 'Sau ZF'}</td>
                                <td className="mono" style={{ fontWeight: 700 }}>
                                  {p.predicted_mod || 'N/A'}
                                </td>
                                <td className="mono">{p.confidence_pct ? `${p.confidence_pct.toFixed(1)}%` : 'N/A'}</td>
                                <td>
                                  <span className={`status-badge ${p.is_correct ? 'status-pass' : 'status-warn'}`}>
                                    {p.is_correct ? 'ĐÚNG' : 'SAI'}
                                  </span>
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

              {/* Scientific Conclusion Box */}
              <div className="card" style={{ marginTop: 16, background: '#f8fafc', borderLeft: '4px solid #1e40af' }}>
                <h4 style={{ margin: '0 0 6px 0', fontSize: 14.5, color: '#1e40af' }}>
                  Ý nghĩa Khoa học & Ứng dụng Thực tiễn
                </h4>
                <div style={{ fontSize: 13.5, color: '#334155', lineHeight: 1.6 }}>
                  {compareResult.scientific_conclusion}
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* ========================================================================= */}
      {/* THÔNG TIN KỸ THUẬT & HỢP ĐỒNG TÍCH HỢP (COLLAPSIBLE CHÂN TRANG)           */}
      {/* ========================================================================= */}
      <div className="card" style={{ marginTop: 24 }}>
        <CollapsibleSection
          title="Thông tin kỹ thuật & Hợp đồng dữ liệu PyTorch CNN"
          subtitle="Quy ước tensor (2, 128), quy tắc chuẩn hóa RMS và hợp đồng tích hợp backend"
          defaultOpen={false}
          variant="technical"
        >
          <div style={{ fontSize: 13, display: 'grid', gap: 10, color: '#475569' }}>
            <div>
              Hệ thống tuân thủ hợp đồng dữ liệu chuẩn hóa RMS theo từng cửa sổ và không áp dụng chuẩn hóa lặp lại khi nạp tensor từ tệp <code className="mono">.npz</code>.
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Tên hợp đồng</th>
                    <th>Vai trò kiến trúc</th>
                  </tr>
                </thead>
                <tbody>
                  {(readiness?.contracts_documented || []).map((c) => (
                    <tr key={c.name}>
                      <td className="mono" style={{ fontWeight: 700 }}>
                        {c.name}
                      </td>
                      <td>{c.description}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </CollapsibleSection>
      </div>
    </div>
  );
};
