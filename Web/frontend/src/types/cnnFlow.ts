export interface ActivationLayer {
  key: string;
  title: string;
  shape: number[];
  description: string;
  channel_indices: number[];
  position_indices: number[];
  values: number[][];
  channel_strengths: number[];
  min: number | null;
  max: number | null;
  mean: number | null;
  zero_fraction: number | null;
  sampled: boolean;
}

export interface ActivationTraceRequest {
  num_payload_symbols?:number;
  cp_length?:number;
  num_taps?:number;
  mode: 'architecture' | 'inference';
  source_mode: 'simulate' | 'dataset';
  dataset_id?: string;
  frame_id: number;
  mod_type: string;
  channel_type: string;
  snr_db: number;
  seed: number;
  run_id?: string;
  training_seed?: number;
  branch: 'ALL' | 'A' | 'B' | 'C';
}

export interface BranchActivationTrace {
  branch: string;
  training_seed: number;
  checkpoint: string;
  layers: ActivationLayer[];
  class_names: string[];
  logits: number[];
  probabilities: number[];
  predicted_class: string;
  is_correct: boolean;
  inference_time_ms: number;
  num_parameters: number;
  is_smoke: boolean;
  recorded_epochs: number | null;
  best_epoch?: number | null;
  checkpoint_metric?: string | null;
  history: Array<{
    epoch: number; train_loss?: number; val_loss?: number; train_acc?: number; val_acc?: number;
    TH1_val_macro_f1?: number; TH2_val_macro_f1?: number; TH5_val_macro_f1?: number;
    val_macro_f1_worst?: number;
  }>;
  history_sampled: boolean;
  history_notice: string | null;
}

export interface ActivationTraceResponse {
  mode: 'architecture' | 'inference';
  run_id: string | null;
  frame_info: {
    source_mode: string; frame_id: number; true_modulation: string; snr_db: number;
    channel_type: string; seed: number; split: string | null;
    dataset_id?: string; dataset_name?: string;
  };
  inputs: Record<string, {shape: number[]; positions: number[]; i: number[]; q: number[]; sampled: boolean}>;
  architecture: ActivationLayer[];
  traces: Record<string, BranchActivationTrace>;
  errors: Record<string, string>;
  display_note: string;
}
