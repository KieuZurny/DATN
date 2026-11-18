"""
CNN Modulation Recognition Package for OFDM Signals.

Modules:
- config: TrainConfig dataclass and validation.
- data: OFDMDataset, data loading, split verification, inspection.
- model: CNN1D architecture, inference API, latency benchmarking.
- train: Training loop, seed control, early stopping, checkpointing.
- evaluate: Evaluation, metrics calculation, comparative summaries.
- plots: Headless plotting utilities.
"""

from Cnn.config import TrainConfig
from Cnn.data import (
    OFDMDataset,
    get_cnn_datasets,
    get_single_split_dataset,
    inspect_dataset,
    load_cnn_bundle,
)
from Cnn.model import CNN1D, benchmark_latency, normalize_raw_iq, predict
from Cnn.train import train_pipeline, train_single_branch
from Cnn.evaluate import (
    evaluate_dataset,
    evaluate_run_directory,
    evaluate_single_checkpoint,
)

__all__ = [
    "TrainConfig",
    "OFDMDataset",
    "load_cnn_bundle",
    "get_cnn_datasets",
    "get_single_split_dataset",
    "inspect_dataset",
    "CNN1D",
    "predict",
    "normalize_raw_iq",
    "benchmark_latency",
    "train_pipeline",
    "train_single_branch",
    "evaluate_dataset",
    "evaluate_run_directory",
    "evaluate_single_checkpoint",
]
