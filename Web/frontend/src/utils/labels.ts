/**
 * Shared Vietnamese Labels & Human-Readable Formatters (`Web/frontend/src/utils/labels.ts`).
 * Maps backend enum values, parameter keys, statuses, and artifact kinds to concise Vietnamese labels
 * without altering any API request/response keys.
 */

import type { RunRecord } from '../types/api';

export const RUN_TYPE_LABELS: Record<string, string> = {
  single_frame: 'Mô phỏng phát – thu',
  snr_sweep: 'Quét đặc tuyến SNR',
  test_suite: 'Kiểm chứng thuật toán',
  dataset_generate: 'Tạo tập dữ liệu',
  dataset_validate: 'Kiểm tra tập dữ liệu',
  cnn_train: 'Huấn luyện nhận dạng CNN',
  cnn_evaluate: 'Đánh giá nhận dạng CNN',
  cnn_benchmark: 'Đo độ trễ CNN',
};

export const STATUS_LABELS: Record<string, string> = {
  succeeded: 'Hoàn tất',
  running: 'Đang chạy',
  queued: 'Đang chờ',
  cancelling: 'Đang hủy',
  cancelled: 'Đã hủy',
  failed: 'Lỗi',
  interrupted: 'Bị gián đoạn',
  passed: 'Đạt',
  error: 'Lỗi thực thi',
  skipped: 'Bỏ qua',
  online: 'Trực tuyến',
};

export const CHANNEL_LABELS: Record<string, string> = {
  awgn: 'Kênh nhiễu trắng (AWGN)',
  rayleigh: 'Kênh đa đường (Rayleigh)',
  all: 'Cả hai kênh (AWGN & Rayleigh)',
};

export const CHANNEL_SHORT_LABELS: Record<string, string> = {
  awgn: 'AWGN',
  rayleigh: 'Rayleigh',
};

export const SPLIT_LABELS: Record<string, string> = {
  train: 'Huấn luyện (Train)',
  val: 'Kiểm định (Validation)',
  test: 'Kiểm tra (Test)',
};

export const CONFIG_PARAM_LABELS: Record<string, string> = {
  schema_version: 'Phiên bản cấu trúc',
  description: 'Mô tả cấu hình',
  modulations: 'Các mức điều chế',
  nfft: 'Số sóng mang FFT (N_FFT)',
  cp_length: 'Độ dài tiền tố vòng (CP)',
  num_payload_symbols: 'Số ký hiệu dữ liệu',
  payload_window_length: 'Chiều dài cửa sổ dữ liệu (L)',
  preamble_type: 'Loại ký hiệu dẫn đường (Preamble)',
  preamble_seed: 'Hạt giống ký hiệu dẫn đường',
  fft_norm: 'Chuẩn biến đổi FFT',
  channel_types: 'Các mô hình kênh hỗ trợ',
  num_taps: 'Số đường truyền đa đường (tap)',
  pdp: 'Phân bố công suất trễ (PDP)',
  snr_db_range: 'Dải SNR đầy đủ (dB)',
  demo_snr_db: 'Dải SNR mẫu (dB)',
  zf_epsilon: 'Hệ số ổn định cân bằng',
  norm_epsilon: 'Hệ số ổn định chuẩn hóa',
  seed: 'Hạt giống ngẫu nhiên',
  split_ratios: 'Tỷ lệ chia tập dữ liệu',
  allow_isi: 'Cho phép nhiễu liên ký hiệu (ISI)',
  branch: 'Nhánh huấn luyện CNN',
  branches: 'Các nhánh huấn luyện CNN',
  epochs: 'Số vòng lặp tối đa (Epochs)',
  max_epochs: 'Số vòng lặp tối đa (Epochs)',
  batch_size: 'Kích thước lô (Batch size)',
  learning_rate: 'Tốc độ học (Learning rate)',
  weight_decay: 'Hệ số suy giảm trọng số (Weight decay)',
  patience: 'Ngưỡng kiên nhẫn dừng sớm (Patience)',
  early_stopping_patience: 'Ngưỡng kiên nhẫn dừng sớm (Patience)',
  dropout_rate: 'Tỷ lệ Dropout',
  conv1_channels: 'Số kênh lọc Conv1',
  conv2_channels: 'Số kênh lọc Conv2',
  fc1_units: 'Số nơ-ron tầng ẩn FC1',
  device: 'Thiết bị tính toán',
  training_seeds: 'Danh sách Seed huấn luyện',
};

export const METRIC_LABELS: Record<string, string> = {
  snr_nominal_db: 'SNR danh định (dB)',
  snr_measured_db: 'SNR đo được (dB)',
  ber_c: 'Tỷ lệ lỗi bit nhánh C (BER)',
  mean_ber_c: 'BER trung bình (nhánh C)',
  evm_b: 'Độ lệch vector lỗi nhánh B (EVM)',
  mean_evm_b: 'EVM trung bình nhánh B',
  evm_c: 'Độ lệch vector lỗi nhánh C (EVM)',
  mean_evm_c: 'EVM trung bình nhánh C',
  channel_nmse: 'Sai số ước lượng kênh LS (NMSE)',
  mean_channel_nmse: 'NMSE ước lượng kênh trung bình',
  rms_a: 'Biên độ hiệu dụng nhánh A (trước chuẩn hóa)',
  rms_b: 'Biên độ hiệu dụng nhánh B (trước chuẩn hóa)',
  rms_c: 'Biên độ hiệu dụng nhánh C (trước chuẩn hóa)',
  bit_errors: 'Số bit sai (nhánh C)',
  total_bits: 'Tổng số bit dữ liệu',
  total_frame_samples: 'Tổng số mẫu toàn khung',
  window_length: 'Chiều dài cửa sổ dữ liệu (L)',
  total_frames_simulated: 'Tổng số khung đã mô phỏng',
  num_frames_per_point: 'Số khung trên mỗi điểm SNR',
  total_samples: 'Tổng số khung trong tập dữ liệu',
  file_size_bytes: 'Dung lượng tệp trên đĩa',
  train_samples: 'Số mẫu tập huấn luyện (Train)',
  val_samples: 'Số mẫu tập kiểm định (Validation)',
  test_samples: 'Số mẫu tập kiểm tra (Test)',
  total: 'Tổng số bài kiểm thử',
  passed: 'Số bài đạt',
  failed: 'Số bài không đạt',
  errors: 'Số bài lỗi thực thi',
  skipped: 'Số bài bỏ qua',
  duration_sec: 'Thời gian chạy (giây)',
  all_passed: 'Kết quả chung',
  accuracy: 'Accuracy cao nhất',
  macro_f1: 'Macro-F1 cao nhất',
  test_accuracy_A: 'Accuracy Nhánh A',
  test_accuracy_B: 'Accuracy Nhánh B',
  test_accuracy_C: 'Accuracy Nhánh C',
  macro_f1_A: 'Macro-F1 Nhánh A',
  macro_f1_B: 'Macro-F1 Nhánh B',
  macro_f1_C: 'Macro-F1 Nhánh C',
};

export const ARTIFACT_KIND_LABELS: Record<string, string> = {
  png: 'Biểu đồ ảnh (.png)',
  svg: 'Biểu đồ vector (.svg)',
  csv: 'Bảng số liệu (.csv)',
  json: 'Báo cáo dữ liệu (.json)',
  npz: 'Tệp mảng tín hiệu (.npz)',
  xml: 'Báo cáo JUnit (.xml)',
  log: 'Nhật ký thực thi (.log)',
};

export const VALIDATION_CHECK_LABELS: Record<string, string> = {
  required_npz_keys: 'Đầy đủ các mảng tín hiệu A, B, C và nhãn',
  branch_A_shape_dtype_finite: 'Nhánh A: đúng kích thước (N, 2, L), số thực hữu hạn',
  branch_B_shape_dtype_finite: 'Nhánh B: đúng kích thước (N, 2, L), số thực hữu hạn',
  branch_C_shape_dtype_finite: 'Nhánh C: đúng kích thước (N, 2, L), số thực hữu hạn',
  branch_A_rms_unit_power: 'Nhánh A: công suất trung bình sau chuẩn hóa bằng 1.0',
  branch_B_rms_unit_power: 'Nhánh B: công suất trung bình sau chuẩn hóa bằng 1.0',
  branch_C_rms_unit_power: 'Nhánh C: công suất trung bình sau chuẩn hóa bằng 1.0',
  labels_range: 'Nhãn điều chế hợp lệ (QPSK, 16QAM, 64QAM)',
  snrs_finite: 'Giá trị SNR hữu hạn trên toàn bộ mẫu',
  split_frame_disjointness: 'Ba tập Train / Validation / Test tách biệt hoàn toàn',
  metadata_consistency: 'Thông tin mô tả khớp với kích thước mảng dữ liệu',
};

export function formatRunType(runType: string): string {
  return RUN_TYPE_LABELS[runType] || runType;
}

export function formatStatus(status: string): string {
  return STATUS_LABELS[status] || status;
}

export function getStatusBadgeClass(status: string): string {
  switch (status) {
    case 'succeeded':
    case 'passed':
    case 'online':
      return 'status-pass';
    case 'failed':
    case 'error':
      return 'status-fail';
    case 'running':
    case 'queued':
    case 'cancelling':
    case 'cancelled':
    case 'interrupted':
    case 'skipped':
      return 'status-warn';
    default:
      return 'status-neutral';
  }
}

export function formatValidationCheckName(name: string): string {
  return VALIDATION_CHECK_LABELS[name] || name;
}

export function formatChannel(ch: string | null | undefined): string {
  if (!ch) return '—';
  return CHANNEL_SHORT_LABELS[ch.toLowerCase()] || ch.toUpperCase();
}

export function formatChannelFull(ch: string | null | undefined): string {
  if (!ch) return '—';
  return CHANNEL_LABELS[ch.toLowerCase()] || ch.toUpperCase();
}

export function formatConfigParamName(param: string): string {
  if (param.startsWith('split_ratios.')) {
    const sub = param.split('.')[1];
    return `Tỷ lệ tập ${SPLIT_LABELS[sub] || sub}`;
  }
  return CONFIG_PARAM_LABELS[param] || param;
}

export function formatConfigValue(param: string, val: any): string {
  if (val === null || val === undefined) return '—';
  if (typeof val === 'boolean') return val ? 'Có' : 'Không';
  if (Array.isArray(val)) {
    if (param === 'channel_types') {
      return val.map((v) => formatChannel(String(v))).join(', ');
    }
    return val.join(', ');
  }
  if (typeof val === 'object') {
    if (param === 'split_ratios' && 'train' in val) {
      return `Train ${(Number(val.train) * 100).toFixed(0)}% / Val ${(Number(val.val) * 100).toFixed(0)}% / Test ${(Number(val.test) * 100).toFixed(0)}%`;
    }
    return JSON.stringify(val);
  }
  return String(val);
}

export function formatMetricValue(key: string, val: any): string {
  if (val === null || val === undefined) return '—';
  if (typeof val === 'boolean') return val ? 'Đạt toàn bộ' : 'Có lỗi';
  if (key === 'file_size_bytes' && typeof val === 'number') {
    return formatBytes(val);
  }
  if (typeof val === 'number') {
    if (key.includes('nmse')) {
      return val === 0 ? '0' : val.toExponential(3);
    }
    if (key.includes('ber')) {
      return val.toFixed(5);
    }
    if (key.includes('evm') || key.includes('accuracy')) {
      return `${(val * 100).toFixed(2)}%`;
    }
    if (Number.isInteger(val)) {
      return val.toLocaleString('vi-VN');
    }
    return val.toFixed(4);
  }
  return String(val);
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return '—';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatRunShortConfig(run: RunRecord): string {
  const parts: string[] = [];
  if (run.run_type === 'single_frame') {
    const mod = run.summary?.mod_type || run.modulations?.[0];
    if (mod) parts.push(mod);
    if (run.channel_type) parts.push(formatChannel(run.channel_type));
    const snr = run.metrics?.snr_nominal_db ?? run.effective_snr_list?.[0];
    if (snr !== undefined) parts.push(`SNR ${snr} dB`);
  } else if (run.run_type === 'snr_sweep') {
    if (run.channel_type) parts.push(formatChannel(run.channel_type));
    const nf = run.metrics?.num_frames_per_point;
    if (nf) parts.push(`${nf} khung/mức`);
  } else if (run.run_type === 'dataset_generate') {
    const n = run.metrics?.total_samples;
    if (n) parts.push(`${Number(n).toLocaleString('vi-VN')} khung`);
    if (run.config?.nfft) parts.push(`FFT ${run.config.nfft}`);
  } else if (run.run_type === 'test_suite') {
    const p = run.metrics?.passed;
    const t = run.metrics?.total;
    if (p !== undefined && t !== undefined) parts.push(`${p}/${t} bài đạt`);
  } else if (run.run_type === 'cnn_train' || run.run_type === 'cnn_evaluate') {
    const anyCfg = run.config as any;
    if (anyCfg?.branch) parts.push(`Nhánh ${anyCfg.branch}`);
    if (anyCfg?.epochs) parts.push(`${anyCfg.epochs} epochs`);
  }
  if (parts.length === 0 && run.config?.nfft) {
    parts.push(`FFT ${run.config.nfft}, CP ${run.config.cp_length}`);
  }
  return parts.join(' • ') || 'Cấu hình chuẩn';
}

export function buildConfigTableRows(
  cfg: any | null | undefined
): Array<{ label: string; value: string; isAdvanced?: boolean }> {
  if (!cfg || typeof cfg !== 'object' || Object.keys(cfg).length === 0) return [];

  const rows: Array<{ label: string; value: string; isAdvanced?: boolean }> = [];

  if (Array.isArray(cfg.modulations) && cfg.modulations.length > 0) {
    rows.push({ label: 'Các mức điều chế', value: cfg.modulations.join(', ') });
  }
  if (cfg.nfft !== undefined) {
    rows.push({ label: 'Số sóng mang FFT (N_FFT)', value: `${cfg.nfft}` });
  }
  if (cfg.cp_length !== undefined) {
    rows.push({ label: 'Độ dài tiền tố vòng (CP)', value: `${cfg.cp_length} mẫu` });
  }
  if (cfg.num_payload_symbols !== undefined) {
    rows.push({ label: 'Số ký hiệu dữ liệu / khung', value: `${cfg.num_payload_symbols}` });
  }
  if (cfg.payload_window_length !== undefined) {
    rows.push({ label: 'Chiều dài cửa sổ dữ liệu (L)', value: `${cfg.payload_window_length} mẫu` });
  }
  if (Array.isArray(cfg.channel_types) && cfg.channel_types.length > 0) {
    rows.push({
      label: 'Mô hình kênh truyền',
      value: cfg.channel_types.map((c: any) => formatChannel(c)).join(', '),
    });
  }
  if (cfg.num_taps !== undefined) {
    rows.push({ label: 'Số đường truyền Rayleigh', value: `${cfg.num_taps} tap (${cfg.pdp || 'uniform'})` });
  }
  if (cfg.split_ratios) {
    rows.push({
      label: 'Tỷ lệ chia Train / Validation / Test',
      value: formatConfigValue('split_ratios', cfg.split_ratios),
    });
  }
  if (cfg.fft_norm !== undefined) {
    rows.push({ label: 'Chuẩn biến đổi FFT', value: String(cfg.fft_norm), isAdvanced: true });
  }
  if (cfg.seed !== undefined) {
    rows.push({ label: 'Hạt giống ngẫu nhiên', value: `${cfg.seed}`, isAdvanced: true });
  }
  if (cfg.preamble_seed !== undefined) {
    rows.push({ label: 'Hạt giống ký hiệu dẫn đường', value: `${cfg.preamble_seed}`, isAdvanced: true });
  }
  if (typeof cfg.zf_epsilon === 'number') {
    rows.push({
      label: 'Hệ số ổn định cân bằng',
      value: cfg.zf_epsilon.toExponential(1),
      isAdvanced: true,
    });
  }
  if (typeof cfg.norm_epsilon === 'number') {
    rows.push({
      label: 'Hệ số ổn định chuẩn hóa',
      value: cfg.norm_epsilon.toExponential(1),
      isAdvanced: true,
    });
  }
  if (cfg.allow_isi !== undefined) {
    rows.push({
      label: 'Cho phép nhiễu liên ký hiệu (ISI)',
      value: cfg.allow_isi ? 'Có' : 'Không',
      isAdvanced: true,
    });
  }

  // Handle CNN-specific config parameters
  if (cfg.branch !== undefined) {
    rows.push({ label: 'Nhánh tín hiệu CNN', value: `Nhánh ${cfg.branch}` });
  }
  if (cfg.epochs !== undefined) {
    rows.push({ label: 'Số vòng lặp (Epochs)', value: `${cfg.epochs}` });
  }
  if (cfg.batch_size !== undefined) {
    rows.push({ label: 'Kích thước lô (Batch size)', value: `${cfg.batch_size}` });
  }
  if (cfg.learning_rate !== undefined) {
    rows.push({ label: 'Tốc độ học (Learning rate)', value: `${cfg.learning_rate}` });
  }
  if (cfg.optimizer !== undefined) {
    rows.push({ label: 'Thuật toán tối ưu', value: String(cfg.optimizer).toUpperCase() });
  }
  if (cfg.device !== undefined) {
    rows.push({ label: 'Thiết bị tính toán', value: String(cfg.device).toUpperCase() });
  }

  // Handle any other key
  const handledKeys = new Set([
    'schema_version', 'description', 'modulations', 'nfft', 'cp_length',
    'num_payload_symbols', 'payload_window_length', 'channel_types', 'num_taps',
    'pdp', 'split_ratios', 'fft_norm', 'seed', 'preamble_seed', 'zf_epsilon',
    'norm_epsilon', 'allow_isi', 'branch', 'epochs', 'batch_size', 'learning_rate',
    'optimizer', 'device', 'snr_db_range', 'demo_snr_db', 'preamble_type'
  ]);

  for (const [k, v] of Object.entries(cfg)) {
    if (!handledKeys.has(k) && v !== null && v !== undefined && typeof v !== 'object') {
      rows.push({ label: formatConfigParamName(k), value: String(v), isAdvanced: true });
    }
  }

  return rows;
}
