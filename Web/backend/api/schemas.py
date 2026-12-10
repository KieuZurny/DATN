"""
Pydantic request/response schemas for OFDM & CNN Lab API.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Literal
from pydantic import BaseModel, Field, model_validator


class CNNCheckpointSelection(BaseModel):
    run_id: str = Field(min_length=1,max_length=128)
    branch: Literal['A','B','C']
    training_seed: int = Field(ge=0,lt=2**32)


class CNNArbitraryEvalRequest(BaseModel):
    selections: List[CNNCheckpointSelection] = Field(min_length=1,max_length=3)
    num_payload_symbols: int = Field(default=2,ge=1,le=32,strict=True)
    cp_length: int = Field(default=16,ge=0,le=32,strict=True)
    num_taps: int = Field(default=8,ge=1,le=16,strict=True)
    channel_mode: Literal['awgn','rayleigh','mixed'] = 'mixed'
    pdp: Literal['uniform','exponential'] = 'uniform'
    snr_values: List[float] = Field(default_factory=lambda:[7.5],min_length=1,max_length=46)
    total_frames: int = Field(default=300,ge=150,le=5000,strict=True)
    eval_seed: int = Field(default=90003,ge=0,lt=2**32,strict=True)

    @model_validator(mode='after')
    def check_snr(self):
        import math
        if len(set(self.snr_values))!=len(self.snr_values) or any(not math.isfinite(v) or not -15<=v<=30 for v in self.snr_values):
            raise ValueError('SNR phải hữu hạn, không trùng, trong [-15,30] dB')
        return self


class CNNNPZTestRequest(BaseModel):
    dataset_id: str = Field(min_length=1,max_length=128)
    split: Literal['test','all'] = 'test'
    selections: List[CNNCheckpointSelection] = Field(min_length=1,max_length=3)


class CNNLiveTestRequest(BaseModel):
    run_id: Optional[str] = Field(default=None, max_length=128)
    training_seed: Optional[int] = Field(default=None, ge=0, lt=2**32)
    selections: Optional[List[CNNCheckpointSelection]] = Field(default=None, min_length=1, max_length=3)
    eval_seed: int = Field(default=90003, ge=0, lt=2**32, strict=True)
    num_payload_symbols: int = Field(default=2, ge=1, le=32, strict=True)
    cp_length: int = Field(default=16, ge=0, le=32, strict=True)
    channel_type: Literal['awgn','rayleigh','both'] = 'both'
    num_taps: int = Field(default=8, ge=1, le=16, strict=True)
    pdp: Literal['uniform','exponential'] = 'uniform'
    snr_mode: Literal['single','sweep'] = 'single'
    snr_db: float = Field(default=7.5, ge=-15, le=30, allow_inf_nan=False)
    snr_min_db: float = Field(default=-10, ge=-15, le=30, allow_inf_nan=False)
    snr_max_db: float = Field(default=20, ge=-15, le=30, allow_inf_nan=False)
    snr_step_db: float = Field(default=2, gt=0, le=45, allow_inf_nan=False)
    total_frames: int = Field(default=300, ge=150, le=5000, strict=True)
    preview_mod_type: Literal['QPSK','16QAM','64QAM'] = '16QAM'
    preview_snr_db: Optional[float] = Field(default=None, ge=-15, le=30, allow_inf_nan=False)

    @model_validator(mode='after')
    def validate_live(self):
        if not self.run_id and not self.selections:
            raise ValueError('Hãy chọn lượt chạy hoặc checkpoint để chấm điểm')
        self.snr_list()
        return self

    def snr_list(self):
        if self.snr_mode == 'single': return [self.snr_db]
        import math
        if self.snr_max_db < self.snr_min_db:
            raise ValueError('SNR cuối phải lớn hơn hoặc bằng SNR đầu')
        count = math.floor((self.snr_max_db-self.snr_min_db)/self.snr_step_db + 1e-9)+1
        if count > 46: raise ValueError('Tối đa 46 mức SNR cho một lượt kiểm thử')
        return [round(self.snr_min_db+i*self.snr_step_db, 6) for i in range(count)]


class ConfigValidateRequest(BaseModel):
    config: Dict[str, Any] = Field(default_factory=dict)


class SaveConfigPresetRequest(BaseModel):
    name: str
    description: str = ""
    config: Dict[str, Any]


class CreateJobRequest(BaseModel):
    job_type: str
    payload: Dict[str, Any] = Field(default_factory=dict)
    sync: bool = False

    @model_validator(mode='after')
    def validate_dynamic_request(self):
        if self.job_type == 'cnn_train' and 'training_mode' not in self.payload and not any(
            key in self.payload for key in ('dataset_id', 'data_path', 'scenario_dataset_ids')
        ):
            self.payload['training_mode'] = 'dynamic'
        if self.job_type=='cnn_train' and self.payload.get('training_mode') not in (None,'dataset','dynamic'):
            raise ValueError('training_mode must be dynamic or dataset')
        if self.job_type=='cnn_train' and self.payload.get('training_mode')=='dynamic':
            from Cnn.ram_benchmark import request_config
            try:
                request_config(self.payload)
            except (TypeError,ValueError) as exc:
                raise ValueError(str(exc)) from exc
        return self


class DatasetEstimateRequest(BaseModel):
    test_generator: bool = False
    config: Dict[str, Any] = Field(default_factory=dict)
    num_frames_per_condition: int = 10
    snr_mode: str = "demo"  # 'demo', 'full', or 'custom'
    custom_snr_list: Optional[List[float]] = None
    channel_types: Optional[List[str]] = None


class DatasetValidatePathRequest(BaseModel):
    npz_path: str
    dataset_name: Optional[str] = None


class CompareRunsRequest(BaseModel):
    run_ids: List[str]


class CNNTrainConfigValidateRequest(BaseModel):
    train_config: Dict[str, Any]


class CNNReceiverCompareRequest(BaseModel):
    num_payload_symbols: Optional[int] = Field(default=None,ge=1,le=32)
    cp_length: Optional[int] = Field(default=None,ge=0,le=32)
    num_taps: Optional[int] = Field(default=None,ge=1,le=16)
    source_mode: str = "simulate"  # 'dataset' or 'simulate'
    dataset_id: Optional[str] = None
    frame_id: Optional[int] = 1
    mod_type: Optional[str] = "16QAM"
    channel_type: Optional[str] = "rayleigh"
    snr_db: Optional[float] = 10.0
    seed: Optional[int] = 2026
    run_id: Optional[str] = None
    branch: Optional[str] = "C"
    training_seed: Optional[int] = Field(default=None, ge=0, lt=2**32)
    assumed_mod: Optional[str] = None
    selected_only: bool = False


class CNNActivationTraceRequest(BaseModel):
    num_payload_symbols: Optional[int] = Field(default=None,ge=1,le=32)
    cp_length: Optional[int] = Field(default=None,ge=0,le=32)
    num_taps: Optional[int] = Field(default=None,ge=1,le=16)
    mode: Literal["architecture", "inference"] = "architecture"
    source_mode: Literal["simulate", "dataset"] = "simulate"
    dataset_id: Optional[str] = Field(default=None, max_length=128)
    frame_id: int = Field(default=1, ge=1)
    mod_type: Literal["QPSK", "16QAM", "64QAM"] = "16QAM"
    channel_type: Literal["awgn", "rayleigh"] = "rayleigh"
    snr_db: float = Field(default=15, ge=-100, le=100, allow_inf_nan=False)
    seed: int = Field(default=2026, ge=0, lt=2**32)
    run_id: Optional[str] = Field(default=None, max_length=128)
    training_seed: Optional[int] = Field(default=None, ge=0, lt=2**32)
    branch: Literal["A", "B", "C", "ALL"] = "ALL"
