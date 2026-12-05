"""
Pydantic request/response schemas for OFDM & CNN Lab API.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Literal
from pydantic import BaseModel, Field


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


class DatasetEstimateRequest(BaseModel):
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
