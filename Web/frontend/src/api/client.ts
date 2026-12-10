import type { ActivationTraceRequest, ActivationTraceResponse } from '../types/cnnFlow';
/**
 * Typed HTTP client for the OFDM & CNN Lab FastAPI backend (`Web/frontend/src/api/client.ts`).
 */

import type {
  CapabilitiesResponse,
  CNNReadinessStatus,
  CNNReceiverCompareRequest,
  CNNReceiverCompareResponse,
  CNNRunDetail,
  CNNRunList,
  ConfigValidationResponse,
  DatasetEstimate,
  DatasetFrameListResponse,
  DatasetFrameView,
  DatasetRecord,
  JobRecord,
  OFDMConfigData,
  RunComparisonResponse,
  RunRecord,
  SavedConfigPreset,
  TestGroupMetadata,
} from '../types/api';

const API_BASE = (import.meta as any).env?.VITE_API_BASE_URL || '/api';

async function requestJson<T>(
  path: string,
  options: RequestInit = {}
): Promise<{ status: number; data: T }> {
  const headers: Record<string, string> = {
    ...(options.headers as Record<string, string> | undefined),
  };
  if (!(options.body instanceof FormData) && !headers['Content-Type']) {
    headers['Content-Type'] = 'application/json';
  }
  const resp = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers,
  });
  let payload: any = null;
  try {
    payload = await resp.json();
  } catch {
    payload = { detail: resp.statusText };
  }
  if (!resp.ok && resp.status !== 422) {
    const detail =
      typeof payload?.detail === 'string'
        ? payload.detail
        : payload?.detail?.message || JSON.stringify(payload?.detail || payload);
    throw new Error(detail || `Lỗi HTTP ${resp.status}`);
  }
  return { status: resp.status, data: payload as T };
}

export const apiClient = {
  async getCapabilities(): Promise<CapabilitiesResponse> {
    const { data } = await requestJson<CapabilitiesResponse>('/capabilities');
    return data;
  },

  async getBaselineConfig(): Promise<ConfigValidationResponse> {
    const { data } = await requestJson<ConfigValidationResponse>('/config/baseline');
    return data;
  },

  async validateConfig(config: Partial<OFDMConfigData> | Record<string, any>): Promise<ConfigValidationResponse> {
    const { data } = await requestJson<ConfigValidationResponse>('/config/validate', {
      method: 'POST',
      body: JSON.stringify({ config }),
    });
    return data;
  },

  async listPresets(): Promise<SavedConfigPreset[]> {
    const { data } = await requestJson<{ items: SavedConfigPreset[] }>('/config/presets');
    return data.items;
  },

  async savePreset(
    name: string,
    description: string,
    config: OFDMConfigData
  ): Promise<SavedConfigPreset> {
    const { status, data } = await requestJson<any>('/config/presets', {
      method: 'POST',
      body: JSON.stringify({ name, description, config }),
    });
    if (status === 422) {
      throw new Error(
        data?.errors?.map((e: any) => `${e.field}: ${e.reason}`).join('; ') ||
          'Cấu hình không hợp lệ.'
      );
    }
    return data as SavedConfigPreset;
  },

  async listTestGroups(): Promise<TestGroupMetadata[]> {
    const { data } = await requestJson<{ groups: TestGroupMetadata[] }>('/test-groups');
    return data.groups;
  },

  async createJob(
    job_type: string,
    payload: Record<string, any>,
    sync: boolean = false
  ): Promise<{ job: JobRecord; run: RunRecord }> {
    const { status, data } = await requestJson<any>('/jobs', {
      method: 'POST',
      body: JSON.stringify({ job_type, payload, sync }),
    });
    if (status === 422) {
      throw new Error(
        typeof data?.detail === 'string' ? data.detail : JSON.stringify(data)
      );
    }
    return data;
  },

  async getJob(jobId: string): Promise<{ job: JobRecord; run: RunRecord }> {
    const { data } = await requestJson<{ job: JobRecord; run: RunRecord }>(
      `/jobs/${encodeURIComponent(jobId)}`
    );
    return data;
  },

  async cancelJob(jobId: string): Promise<{ job: JobRecord; run: RunRecord }> {
    const { data } = await requestJson<{ job: JobRecord; run: RunRecord }>(
      `/jobs/${encodeURIComponent(jobId)}/cancel`,
      { method: 'POST' }
    );
    return data;
  },

  async listRuns(params: {
    run_type?: string;
    status?: string;
    dataset_id?: string;
    channel_type?: string;
    branch?: string;
    search?: string;
    limit?: number;
    offset?: number;
  } = {}): Promise<{ total: number; items: RunRecord[] }> {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== '') {
        qs.set(k, String(v));
      }
    });
    const queryStr = qs.toString() ? `?${qs.toString()}` : '';
    const { data } = await requestJson<{ total: number; items: RunRecord[] }>(
      `/runs${queryStr}`
    );
    return data;
  },

  async getRun(runId: string): Promise<RunRecord> {
    const { data } = await requestJson<RunRecord>(`/runs/${encodeURIComponent(runId)}`);
    return data;
  },

  async compareRuns(runIds: string[]): Promise<RunComparisonResponse> {
    const { status, data } = await requestJson<any>('/runs/compare', {
      method: 'POST',
      body: JSON.stringify({ run_ids: runIds }),
    });
    if (status === 422) {
      throw new Error(typeof data?.detail === 'string' ? data.detail : 'Không thể so sánh các lần chạy.');
    }
    return data as RunComparisonResponse;
  },

  async estimateDataset(params: {
    test_generator?: boolean;
    config: OFDMConfigData;
    num_frames_per_condition: number;
    snr_mode: string;
    custom_snr_list?: number[] | null;
    channel_types?: string[] | null;
  }): Promise<DatasetEstimate> {
    const { status, data } = await requestJson<any>('/datasets/estimate', {
      method: 'POST',
      body: JSON.stringify(params),
    });
    if (status === 422 || !data?.valid) {
      const msg =
        data?.errors?.map((e: any) => `${e.field}: ${e.reason}`).join('; ') ||
        data?.detail ||
        'Không thể ước tính bộ dữ liệu.';
      throw new Error(msg);
    }
    return data.estimate as DatasetEstimate;
  },

  async listDatasets(): Promise<DatasetRecord[]> {
    const { data } = await requestJson<{ items: DatasetRecord[] }>('/datasets');
    return data.items;
  },

  async getDataset(datasetId: string): Promise<DatasetRecord> {
    const { data } = await requestJson<DatasetRecord>(
      `/datasets/${encodeURIComponent(datasetId)}`
    );
    return data;
  },

  async listDatasetFrames(
    datasetId: string,
    params: {
      mod_type?: string;
      channel_type?: string;
      snr_db?: number;
      split?: string;
      limit?: number;
    } = {}
  ): Promise<DatasetFrameListResponse> {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== '') {
        qs.set(k, String(v));
      }
    });
    const queryStr = qs.toString() ? `?${qs.toString()}` : '';
    const { data } = await requestJson<DatasetFrameListResponse>(
      `/datasets/${encodeURIComponent(datasetId)}/frames${queryStr}`
    );
    return data;
  },

  async getDatasetFrame(datasetId: string, frameId: number): Promise<DatasetFrameView> {
    const { data } = await requestJson<DatasetFrameView>(
      `/datasets/${encodeURIComponent(datasetId)}/frames/${frameId}`
    );
    return data;
  },

  async validateDatasetByPath(npzPath: string, datasetName?: string): Promise<DatasetRecord> {
    const { status, data } = await requestJson<any>('/datasets/validate-path', {
      method: 'POST',
      body: JSON.stringify({ npz_path: npzPath, dataset_name: datasetName || null }),
    });
    if (status === 422) {
      throw new Error(typeof data?.detail === 'string' ? data.detail : 'Kiểm định bộ dữ liệu thất bại.');
    }
    return data.dataset as DatasetRecord;
  },

  async uploadDatasetFiles(
    npzFile: File,
    metaFile?: File | null,
    datasetName?: string
  ): Promise<DatasetRecord> {
    const form = new FormData();
    form.append('npz_file', npzFile);
    if (metaFile) {
      form.append('meta_file', metaFile);
    }
    if (datasetName) {
      form.append('dataset_name', datasetName);
    }
    const { status, data } = await requestJson<any>('/datasets/upload', {
      method: 'POST',
      body: form,
    });
    if (status === 422) {
      throw new Error(typeof data?.detail === 'string' ? data.detail : 'Tải lên bộ dữ liệu thất bại.');
    }
    return data.dataset as DatasetRecord;
  },

  async getCnnReadiness(datasetId?: string): Promise<CNNReadinessStatus> {
    const qs = datasetId ? `?dataset_id=${encodeURIComponent(datasetId)}` : '';
    const { data } = await requestJson<CNNReadinessStatus>(`/cnn/readiness${qs}`);
    return data;
  },

  async validateCnnTrainConfig(trainConfig: Record<string, any>): Promise<{
    valid: boolean;
    train_config?: Record<string, any>;
    errors: Array<{ field: string; reason: string; suggestion: string }>;
  }> {
    const { data } = await requestJson<any>('/cnn/validate-config', {
      method: 'POST',
      body: JSON.stringify({ train_config: trainConfig }),
    });
    return data;
  },

  async listCnnRuns(): Promise<CNNRunList> {
    const { data } = await requestJson<CNNRunList>('/cnn/runs');
    return data;
  },

  async getCnnRun(runId: string, trainingSeed?: number): Promise<CNNRunDetail> {
    const { data } = await requestJson<CNNRunDetail>(`/cnn/runs/${encodeURIComponent(runId)}${trainingSeed === undefined ? '' : `?training_seed=${trainingSeed}`}`);
    return data;
  },

  async getRamActive(): Promise<import('../types/api').RAMActiveState> {
    const {status,data}=await requestJson<import('../types/api').RAMActiveState>('/cnn/ram-active');
    if(status!==200)throw new Error((data as any).detail||'Không thể đọc trọng số hiện hành');return data;
  },
  async resetRamBranch(branch:string): Promise<import('../types/api').RAMActiveState> {
    const {status,data}=await requestJson<import('../types/api').RAMActiveState>('/cnn/ram-active/reset',{method:'POST',body:JSON.stringify({branch,confirm:true})});
    if(status!==200)throw new Error((data as any).detail||'Không thể xóa trọng số');return data;
  },
  async npzTestCnn(payload:{dataset_id:string;split:'test'|'all';selections:import('../types/api').CNNArbitraryEvalRequest['selections']}): Promise<import('../types/api').CNNLiveTestResponse> {
    const {status,data}=await requestJson<import('../types/api').CNNLiveTestResponse>('/cnn/npz-test',{method:'POST',body:JSON.stringify(payload)});
    if(status!==200)throw new Error((data as any).detail||'Không chấm được NPZ');return data;
  },
  async liveTestCnn(payload: import('../types/api').CNNLiveTestRequest): Promise<import('../types/api').CNNLiveTestResponse> {
    const {status,data}=await requestJson<import('../types/api').CNNLiveTestResponse>('/cnn/live-test', {method:'POST',body:JSON.stringify(payload)});
    if(status!==200) {
      const detail=(data as any)?.detail;
      throw new Error(typeof detail==='string'?detail:JSON.stringify(detail||data));
    }
    return data;
  },

  async evaluateArbitraryCnn(payload: import('../types/api').CNNArbitraryEvalRequest): Promise<import('../types/api').CNNArbitraryEvalResponse> {
    const {data}=await requestJson<import('../types/api').CNNArbitraryEvalResponse>('/cnn/arbitrary-eval', {method:'POST',body:JSON.stringify(payload)});
    return data;
  },

  async compareReceiver(req: CNNReceiverCompareRequest): Promise<CNNReceiverCompareResponse> {
    const { status, data } = await requestJson<CNNReceiverCompareResponse>('/cnn/receiver-compare', {
      method: 'POST',
      body: JSON.stringify(req),
    });
    if (status === 422) {
      throw new Error((data as unknown as { detail?: string }).detail || 'Không thể nhận dạng khung.');
    }
    return data;
  },

  async getActivationTrace(req: ActivationTraceRequest): Promise<ActivationTraceResponse> {
    const { status, data } = await requestJson<ActivationTraceResponse>('/cnn/activation-trace', {
      method: 'POST', body: JSON.stringify(req),
    });
    if (status !== 200) {
      const detail = (data as any)?.detail;
      throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail || data));
    }
    return data;
  },

  getArtifactDownloadUrl(artifactId: string): string {
    return `${API_BASE}/artifacts/${encodeURIComponent(artifactId)}/download`;
  },
};
