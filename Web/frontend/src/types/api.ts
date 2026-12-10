/**
 * TypeScript Data & API Contracts for OFDM & CNN Lab (`Web/frontend/src/types/api.ts`).
 * Strictly aligned with the runtime JSON structures returned by `Web/backend/`.
 */

export interface SplitRatios {
  train: number;
  val: number;
  test: number;
}

export interface OFDMConfigData {
  schema_version: string;
  description: string;
  modulations: string[];
  nfft: number;
  cp_length: number;
  num_payload_symbols: number;
  preamble_type: string;
  preamble_seed: number;
  fft_norm: string;
  channel_types: string[];
  num_taps: number;
  pdp: string;
  snr_db_range: number[];
  demo_snr_db: number[];
  zf_epsilon: number;
  norm_epsilon: number;
  seed: number;
  split_ratios: SplitRatios;
  allow_isi: boolean;
  payload_window_length: number;
}

export interface DerivedParameters {
  num_preamble_symbols: number;
  samples_per_symbol: number;
  preamble_samples_with_cp: number;
  payload_samples_with_cp: number;
  total_frame_samples: number;
  payload_window_length: number;
  max_channel_delay_samples: number;
  cp_margin_samples: number;
  isi_free: boolean;
  expected_tap_power_uniform: number;
  reference_tx_power: number;
  bits_per_frame_by_modulation: Record<string, number>;
  label_mapping: Record<string, number>;
}

export interface FieldValidationError {
  field: string;
  reason: string;
  suggestion: string;
}

export interface ConfigValidationResponse {
  valid: boolean;
  config: OFDMConfigData | null;
  derived: DerivedParameters;
  errors: FieldValidationError[];
}

export interface SavedConfigPreset {
  config_id: string;
  name: string;
  description: string;
  config: OFDMConfigData;
  derived?: DerivedParameters;
  created_at: string;
}

export interface EnvironmentInfo {
  gpu_available?: boolean;
  device_name?: string;
  python_version: string;
  platform: string;
  numpy_version: string;
  fastapi_version: string;
  pydantic_version: string;
  torch_version: string | null;
  code_version?: string;
  git_commit?: string;
}

export interface TestGroupMetadata {
  group_id: string;
  name: string;
  description: string;
  files?: string[];
  targets?: string[];
}

export interface TestCaseResult {
  name: string;
  classname: string;
  title?: string;
  condition: string;
  tolerance: string;
  duration_sec?: number;
  time_sec?: number;
  status: string;
  error_detail?: string | null;
  failure_detail?: string | null;
}

export interface ArtifactRecord {
  artifact_id: string;
  run_id: string | null;
  dataset_id: string | null;
  name: string;
  kind: string;
  mime_type: string;
  file_path: string;
  size_bytes: number;
  complete?: number;
  created_at: string;
}

export type JobStatus =
  | 'queued'
  | 'running'
  | 'cancelling'
  | 'cancelled'
  | 'succeeded'
  | 'failed'
  | 'interrupted';

export interface JobRecord {
  job_id: string;
  run_id: string;
  job_type: string;
  status: JobStatus;
  current_step: string;
  completed_units: number | null;
  total_units: number | null;
  progress_ratio: number | null;
  error_text: string | null;
  request: Record<string, any>;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
}

export interface RunRecord {
  run_id: string;
  job_id: string | null;
  run_type: string;
  title: string;
  status: JobStatus;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  duration_sec: number | null;
  config: OFDMConfigData;
  effective_snr_list: number[];
  seed: number | null;
  channel_type: string | null;
  modulations: string[];
  branch: string | null;
  dataset_id: string | null;
  dataset_fingerprint: string | null;
  code_version: string | null;
  environment: EnvironmentInfo;
  metrics: Record<string, any>;
  summary: Record<string, any>;
  logs_text: string;
  error_text: string | null;
  artifacts?: ArtifactRecord[];
}

export interface EncodedComplex1D {
  length: number;
  i: number[];
  q: number[];
  mag: number[];
  phase_rad: number[];
  phase_deg: number[];
  non_finite_count: number;
  non_finite_reason: string | null;
}

export interface SubcarrierCell {
  m: number;
  k: number;
  flat_index: number;
  tx_i: number;
  tx_q: number;
  tx_mag: number;
  tx_phase_deg: number;
  tx_bits: string;
  rx_b_i: number;
  rx_b_q: number;
  rx_c_i: number;
  rx_c_q: number;
  rx_bits_c: string;
  bit_errors: number;
}

export interface SubcarrierRow {
  k: number;
  is_dc_bin: boolean;
  preamble_bpsk: number;
  columns: SubcarrierCell[];
}

export interface BranchInspectorData {
  branch: 'A' | 'B' | 'C';
  name: string;
  scatter_label: string;
  rms_before_norm: number;
  norm_scale_factor: number;
  power_before_norm: number;
  power_after_norm: number;
  evm_rms?: number;
  ber_oracle?: number;
  bit_errors?: number;
  total_bits?: number;
  raw: EncodedComplex1D | null;
  normalized: EncodedComplex1D;
  reference_in_normalized_coords?: EncodedComplex1D;
}

export interface SingleFrameSummary {
  frame_id: number;
  seed_used: number;
  mod_type: string;
  mod_label: number;
  bits_per_symbol: number;
  channel_type: string;
  has_diagnostics: boolean;
  config: OFDMConfigData;
  derived: DerivedParameters;
  meta: {
    frame_id: number;
    mod_type: string;
    mod_label: number;
    channel_type: string;
    snr_nominal_db: number;
    snr_measured_db: number;
    noise_variance: number;
    instantaneous_channel_power: number;
    channel_nmse: number;
    evm_B: number;
    evm_C: number;
    ber_C: number;
    rms_A: number;
    rms_B: number;
    rms_C: number;
  };
  subcarrier_grid: {
    nfft: number;
    num_payload_symbols: number;
    orientation_note: string;
    rows: SubcarrierRow[];
  };
  time_domain: {
    total_tx_samples: number;
    total_rx_samples: number;
    axis_unit: string;
    tx_signal: EncodedComplex1D;
    rx_signal: EncodedComplex1D;
    rx_full_convolved_length: number;
    segments: Array<{
      segment_id: string;
      label: string;
      kind: string;
      symbol_index: number;
      start_sample: number;
      end_sample: number;
      length: number;
      copied_from_sample_range?: [number, number];
      in_classification_window?: boolean;
    }>;
    symbols: Array<{
      symbol_order?: number;
      symbol_Order?: number;
      payload_index?: number;
      symbol_type: 'preamble' | 'payload';
      label: string;
      freq_bins: EncodedComplex1D;
      ifft_no_cp: EncodedComplex1D;
      with_cp: EncodedComplex1D;
      cp_length: number;
      nfft: number;
      cp_source_range_in_ifft: [number, number] | number[];
      cp_target_range_in_with_cp: [number, number] | number[];
      useful_range_in_with_cp: [number, number];
      frame_sample_range: [number, number];
    }>;
  };
  branches: {
    window_length: number;
    nfft: number;
    num_payload_symbols: number;
    norm_epsilon: number;
    reference_constellation_unit: EncodedComplex1D;
    A: BranchInspectorData;
    B: BranchInspectorData;
    C: BranchInspectorData;
  };
  channel: {
    channel_type: string;
    num_taps: number;
    pdp: string;
    instantaneous_power: number;
    snr_nominal_db: number;
    snr_measured_db: number;
    noise_variance: number;
    nmse: number;
    zf_epsilon: number;
    taps: Array<{
      tap_index: number;
      delay_samples: number;
      i: number;
      q: number;
      magnitude: number;
      power: number;
      phase_deg: number;
      expected_pdp_power: number;
    }>;
    h_true: EncodedComplex1D & { mag_db: number[]; note: string };
    h_hat: EncodedComplex1D & {
      mag_db: number[];
      error_power_per_bin: number[];
      note: string;
    };
  };
}

export interface DatasetEstimate {
  snr_mode: string;
  effective_snr_list: number[];
  effective_channel_types: string[];
  modulations: string[];
  num_frames_per_condition: number;
  total_conditions: number;
  total_samples: number;
  window_length: number;
  min_abc_bytes: number;
  min_abc_kb: number;
  min_abc_mb: number;
  byte_formula: string;
  split_counts: {
    train: number;
    val: number;
    test: number;
  };
  per_condition_split_counts: {
    train: number;
    val: number;
    test: number;
  };
  rounding_rule: string;
  warnings: string[];
}

export interface DatasetRecord {
  dataset_id: string;
  name: string;
  run_id: string | null;
  npz_path: string;
  meta_path: string;
  fingerprint: string;
  schema_version: string;
  total_samples: number;
  window_length: number;
  file_size_bytes: number;
  seed: number | null;
  config: OFDMConfigData;
  summary: {
    total_samples: number;
    window_length: number;
    tensor_shape: [number, number, number];
    dtype: string;
    min_abc_bytes: number;
    class_counts: Record<string, number>;
    channel_counts: Record<string, number>;
    snr_counts: Record<string, number>;
    snr_values: number[];
    split_counts: Record<string, number>;
    split_by_class: Record<string, Record<string, number>>;
    mean_ber_c: number | null;
    mean_channel_nmse: number | null;
    frame_id_min: number;
    frame_id_max: number;
  };
  validation: {
    valid: boolean;
    total_samples: number;
    window_length: number;
    checks: Array<{ name: string; passed: boolean; detail: string }>;
    errors: string[];
  };
  has_diagnostics: boolean;
  created_at: string;
  artifacts?: ArtifactRecord[];
}

export interface DatasetFrameListItem {
  frame_id: number;
  sample_index: number;
  mod_type: string;
  mod_label: number;
  channel_type: string;
  snr_nominal_db: number;
  split: number;
  split_name: string;
  ber_C: number | null;
}

export interface DatasetFrameListResponse {
  dataset_id: string;
  total_matching: number;
  returned_count: number;
  items: DatasetFrameListItem[];
}

export interface DatasetFrameView {
  web_frame_key: string;
  dataset_id: string;
  dataset_name: string;
  frame_id: number;
  sample_index: number;
  mod_type: string;
  mod_label: number;
  split: number;
  split_name: string;
  snr_nominal_db: number;
  channel_type: string;
  window_length: number;
  has_diagnostics: boolean;
  missing_diagnostics_notice: string;
  frame_record: {
    frame_id?: number;
    mod_type?: string;
    mod_label?: number;
    channel_type?: string;
    snr_nominal_db?: number;
    snr_measured_db?: number;
    channel_nmse?: number;
    evm_B?: number;
    evm_C?: number;
    ber_C?: number;
    rms_A?: number;
    rms_B?: number;
    rms_C?: number;
  };
  reference_constellation_unit: EncodedComplex1D;
  branches: {
    A: {
      normalized: EncodedComplex1D;
      raw: null;
      rms_before_norm: number | null;
      power_after_norm: number;
    };
    B: {
      normalized: EncodedComplex1D;
      raw: null;
      rms_before_norm: number | null;
      power_after_norm: number;
      reference_in_normalized_coords: EncodedComplex1D;
    };
    C: {
      normalized: EncodedComplex1D;
      raw: null;
      rms_before_norm: number | null;
      power_after_norm: number;
      reference_in_normalized_coords: EncodedComplex1D;
    };
  };
}

export interface CNNReadinessStatus {
  phase: string;
  overall_can_train: boolean;
  overall_can_evaluate: boolean;
  selected_dataset_id: string | null;
  checklist: Array<{
    key: string;
    label: string;
    ready: boolean;
    detail: string;
  }>;
  dataset_manifest: Record<string, any> | null;
  default_train_config: Record<string, any>;
  contracts_documented: Array<{
    name: string;
    description: string;
  }>;
}

export interface CapabilitiesResponse {
  status: string;
  phase: string;
  supported_jobs: string[];
  phase2_jobs_locked: string[];
  environment: EnvironmentInfo;
  baseline_config: OFDMConfigData;
  baseline_derived: DerivedParameters;
  test_groups: TestGroupMetadata[];
  latest_test_suite_metrics: {
    total: number;
    passed: number;
    failed: number;
    errors: number;
    skipped: number;
    duration_sec: number;
    all_passed: boolean;
  } | null;
  datasets_count: number;
  recent_runs: RunRecord[];
  cnn_readiness: CNNReadinessStatus;
}

export interface RunComparisonResponse {
  compared_at: string;
  run_ids: string[];
  runs: RunRecord[];
  config_diff: Array<{
    parameter: string;
    values_by_run: Record<string, any>;
    is_different: boolean;
  }>;
  warnings: string[];
  ofdm_physical_metrics: Array<Record<string, any>>;
  cnn_classification_metrics: Array<Record<string, any>>;
  metric_separation_note: string;
}

export interface CNNBestRun {
  storage?: string;
  training_mode?: 'dynamic' | 'dataset';
  peak_vram_mb?: number;
  total_generated_frames?: number;
  run_id: string;
  branch: 'A' | 'B' | 'C';
  training_seed: number;
  best_epoch: number | null;
  checkpoint_path: string;
  scenario_dataset_ids: Record<'TH1' | 'TH2' | 'TH5', string | null>;
  dataset_names: Record<'TH1' | 'TH2' | 'TH5', string>;
  dataset_fingerprints: Record<string, { npz_sha256?: string; json_sha256?: string; benchmark_fingerprint?:string }>;
  validation_by_scenario: Record<'TH1' | 'TH2' | 'TH5', { macro_f1: number; accuracy: number }>;
  worst_macro_f1: number;
  mean_macro_f1: number;
  mean_accuracy: number;
}

export interface CNNRunList {
  items: CNNRunSummary[];
  total: number;
  best_runs: CNNBestRun[];
  best_runs_by_dataset: CNNBestRun[];
}

export interface CNNRunSummary {
  storage?: string;
  benchmark_protocol?: RAMBenchmarkProtocol | null;
  training_mode?: 'dynamic' | 'dataset';
  architecture?: string;
  total_generated_frames?: number;
  peak_vram_mb?: number;
  dynamic_stream_manifest?: DynamicTrainConfig;
  run_id: string;
  folder_name?: string;
  title: string;
  status: string;
  created_at: string | null;
  duration_sec: number | null;
  branches: string[];
  dataset_name: string;
  dataset_id: string | null;
  metrics: Record<string, any>;
  source: string;
  path?: string;
  scenario_dataset_ids?: Record<'TH1' | 'TH2' | 'TH5', string | null> | null;
  validation_records?: CNNBestRun[];
}

export interface PerClassMetric {
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface CNNBranchLatency {
  branch: string;
  device: string;
  window_length: number;
  num_params: number;
  num_runs: number;
  steps_included: string;
  cnn_forward: {
    mean_ms: number;
    std_ms: number;
    p50_ms: number;
    p95_ms: number;
    p99_ms: number;
  };
  branch_pipeline: {
    mean_ms: number;
    std_ms: number;
    p50_ms: number;
    p95_ms: number;
    p99_ms: number;
  };
  dsp_overhead_mean_ms: number;
}

export interface CNNBranchDetail {
  total_generated_frames?:number;
  peak_vram_mb?:number;
  branch: string;
  seed: number;
  history: Array<{
    epoch: number;
    train_loss: number;
    train_acc: number;
    val_loss: number;
    val_acc: number;
    lr: number;
    time_sec: number;
    val_macro_f1_worst?: number;
    val_macro_f1_mean?: number;
    TH1_val_macro_f1?: number;
    TH2_val_macro_f1?: number;
    TH5_val_macro_f1?: number;
  }>;
  best_epoch: number | null;
  best_val_loss: number | null;
  best_val_acc: number | null;
  best_validation_by_scenario?: Record<string, { loss: number; accuracy: number; macro_f1: number }> | null;
  metrics: {
    total_samples?: number;
    overall_accuracy?: number;
    macro_f1?: number;
    per_snr?: Record<string, { accuracy: number | null; count: number }>;
    per_channel?: Record<string, { accuracy: number | null; count: number }>;
    per_snr_channel?: Record<string, Record<string, { accuracy: number | null; count: number }>>;
    per_class?: Record<string, PerClassMetric>;
    per_class_by_channel?: Record<string, Record<string, PerClassMetric>>;
  };
  confusion_matrix_raw: number[][];
  confusion_matrix_norm: Array<Array<number | null>>;
  confusion_matrices_by_channel?: Record<
    string,
    { raw: number[][]; norm: Array<Array<number | null>> }
  >;
  has_checkpoint: boolean;
  checkpoint_size_bytes: number;
}

export interface CNNRunDetail {
  storage?: string;
  benchmark_protocol?: RAMBenchmarkProtocol | null;
  training_mode?: 'dynamic' | 'dataset';
  architecture?: string;
  total_generated_frames?: number;
  peak_vram_mb?: number;
  dynamic_stream_manifest?: DynamicTrainConfig;
  available_seeds: number[];
  training_seed: number | null;
  dataset_id: string | null;
  dataset_name: string;
  run_id: string;
  run_dir: string;
  effective_config: Record<string, any>;
  split_evaluated: string;
  class_names: string[];
  branch_details: Record<string, CNNBranchDetail>;
  scenario_evaluation?: {
    scenario_datasets: Record<string, { dataset_id: string | null; name: string; window_length: number }>;
    results: CNNScenarioResult[];
  } | null;
  scenario_latency?: {
    protocol: { benchmark_id: string; device: string; batch_size: number; warmup: number; num_runs: number;
      platform: string; processor: string; torch_threads: number; scope: string };
    results: Array<{ scenario: 'TH1' | 'TH2' | 'TH5'; branch: 'A' | 'B' | 'C'; seed: number;
      latency: CNNBranchLatency; traditional: { mean_ms: number; std_ms: number; p50_ms: number; p95_ms: number;
        steps_included: string; assumed_modulation: string } }>;
  } | null;
  seed_aggregate?: Record<string, any> | null;
  latency_benchmark?: Record<string, CNNBranchLatency> | null;
  comparative_curves: {
    snr_curves_overall: Record<string, Record<string, number | null>>;
    snr_curves_awgn: Record<string, Record<string, number | null>>;
    snr_curves_rayleigh: Record<string, Record<string, number | null>>;
    random_baseline: number;
  };
  artifacts: Array<{
    name: string;
    relative_path: string;
    size_bytes: number;
  }>;
}

export interface CNNScenarioResult {
  scenario: 'TH1' | 'TH2' | 'TH5';
  branch: 'A' | 'B' | 'C';
  seed: number;
  dataset_name: string;
  accuracy: number;
  macro_f1: number;
  samples: number;
  class_names: string[];
  confusion_matrix: number[][];
  confusion_matrices_by_channel?: Record<string, number[][]>;
  confusion_matrices_by_snr?: Record<string, { raw: number[][]; by_channel: Record<string, number[][]> }>;
  per_snr: Record<string, { accuracy: number | null; count: number }>;
  per_snr_channel: Record<string, Record<string, { accuracy: number | null; count: number }>>;
}

export interface CNNReceiverCompareRequest {
  num_payload_symbols?:number;
  cp_length?:number;
  num_taps?:number;
  training_seed?: number;
  source_mode: 'dataset' | 'simulate';
  dataset_id?: string | null;
  frame_id?: number;
  mod_type?: string;
  channel_type?: string;
  snr_db?: number;
  seed?: number;
  run_id?: string | null;
  branch?: string;
  assumed_mod?: string | null;
  selected_only?: boolean;
}

export interface CNNReceiverCompareResponse {
  frame_info: {
    frame_id: number;
    true_modulation: string;
    channel_type: string;
    snr_db: number;
    seed: number | null;
    source_mode: string;
    window_length?: number;
  };
  traditional_receiver: {
    assumed_modulation: string;
    is_assumed_correct: boolean;
    ber: number | null;
    evm_b_pct: number | null;
    evm_c_pct: number | null;
    constellation_B: { i: number[]; q: number[] };
    constellation_C: { i: number[]; q: number[] };
    note: string;
  };
  cnn_receiver: {
    evaluated_branch: string;
    predicted_modulation: string;
    confidence_pct: number;
    is_correct: boolean;
    probabilities: Record<string, number>;
    branch_predictions: Record<
      string,
      {
        branch: string;
        predicted_mod: string;
        confidence_pct: number;
        is_correct: boolean;
        probabilities?: Record<string, number>;
        inference_time_ms?: number;
        error?: string;
      }
    >;
    ber_after_cnn: number | null;
    bit_recovery_status: string;
    inference_time_ms: number;
    note: string;
  };
  scientific_conclusion: string;
}

export interface DynamicTrainConfig {
 samples_per_epoch:number; batch_size:number; snr_min_db:number; snr_max_db:number;
 payload_symbols_choices:number[]; cp_choices:number[]; min_taps:number; max_taps:number;
}
export interface RAMBenchmarkProtocol {
 train_seed:number; val_seed:number; test_seed:number; val_samples:number; test_samples:number;
 storage:string; waveform_disk_bytes:number; generator_version:number;
}
export interface RAMActiveState {
 branches:Record<'A'|'B'|'C',{has_weights:boolean;total_epochs:number;total_frames_seen:number;best_epoch:number|null;best_macro_f1:number|null}>;
 protocol:{train_seed:number;val_seed:number;test_seed:number;val_samples:number;test_samples:number}|null;
}
export interface CNNLiveTestRequest {
 selections:CNNArbitraryEvalRequest['selections']; eval_seed:number; num_payload_symbols:number;
 cp_length:number; channel_type:'awgn'|'rayleigh'|'both'; num_taps:number; pdp:'uniform'|'exponential';
 snr_mode:'single'|'sweep'; snr_db:number; snr_min_db:number; snr_max_db:number; snr_step_db:number;
 total_frames:number; preview_mod_type:'QPSK'|'16QAM'|'64QAM'; preview_snr_db?:number;
}
export interface CNNVisualSample {
 frame_index:number; modulation:string; snr_db:number; channel_type:string; window_length:number;
 positions:number[]; sampled:boolean; A:{i:number[];q:number[]}; B:{i:number[];q:number[]}; C:{i:number[];q:number[]};
 reference_constellation:{i:number[];q:number[]}; reference_constellation_B?:{i:number[];q:number[]}; true_bit_count?:number;
 traditional_receiver:{assumed_modulation:string;ber:number|null;note:string};
 branch_predictions:Record<string,{predicted_modulation:string;probabilities:Record<string,number>;ber:number|null;ber_note:string}>;
}
export interface CNNLiveTestResponse {
 config_summary:{source?:string;dataset_name?:string;split?:string;window_length:number;cp_length:number;num_taps:number;has_isi:boolean;total_frames:number;eval_seed:number;snr_list:number[];waveform_disk_bytes:number};
 branch_metrics:Record<string,CNNTestBranchMetrics>;
 visual_sample:CNNVisualSample; visual_samples:Record<string,CNNVisualSample>; elapsed_ms:number;generation_ms:number;device:string;
}
export type CNNTestBranchMetrics=CNNArbitraryEvalResponse['results'][number]&{confusion_matrix_raw:number[][];confusion_matrix_norm:number[][];
 per_channel_metrics?:Record<string,Omit<CNNTestBranchMetrics,'per_channel_metrics'>>};
export interface CNNArbitraryEvalRequest {
 selections:Array<{run_id:string; branch:'A'|'B'|'C'; training_seed:number}>;
 num_payload_symbols:number; cp_length:number; num_taps:number; pdp:'uniform'|'exponential';
 channel_mode:'awgn'|'rayleigh'|'mixed'; snr_values:number[]; total_frames:number; eval_seed:number;
}
export interface CNNArbitraryEvalResponse {
 config:CNNArbitraryEvalRequest; has_isi:boolean; window_length:number; total_frames:number;
 generation_ms:number; device:string; snr_reference:string;
 results:Array<{branch:string; accuracy:number; macro_f1:number; inference_ms:number; class_names:string[];
 confusion_matrix:number[][]; per_class:Record<string,PerClassMetric>; per_snr:Record<string,{accuracy:number;count:number}>}>;
}
