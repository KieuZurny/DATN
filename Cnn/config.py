"""
Configuration Module for CNN Modulation Recognition.

Defines training hyperparameters, model architecture parameters,
validation rules, and JSON serialization.

References:
- docs/specifications/cnn_build_prompt.md (Sections 4, 5, 6)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List


VALID_BRANCHES = {"A", "B", "C"}
VALID_DEVICES = {"auto", "cpu", "cuda"}


@dataclass
class TrainConfig:
    """Hyperparameters and architectural settings for CNN training."""

    # Optimizer & Training Schedule
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 64
    max_epochs: int = 50
    patience: int = 8
    min_delta: float = 1e-4

    # Execution Scope & Reproducibility
    branches: List[str] = field(default_factory=lambda: ["A", "B", "C"])
    training_seeds: List[int] = field(default_factory=lambda: [2026])
    device: str = "auto"
    num_workers: int = 0

    # Model Architecture (1D CNN Baseline)
    conv1_channels: int = 64
    conv1_kernel: int = 7
    conv2_channels: int = 128
    conv2_kernel: int = 5
    fc1_units: int = 64
    dropout_rate: float = 0.3

    def __post_init__(self) -> None:
        """Validate fields upon initialization."""
        self.validate()

    def validate(self) -> None:
        """Strictly validate all hyperparameters."""
        # Learning rate
        if isinstance(self.learning_rate, bool) or not isinstance(self.learning_rate, (int, float)) or not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be a positive finite float, got {self.learning_rate}")

        # Weight decay
        if isinstance(self.weight_decay, bool) or not isinstance(self.weight_decay, (int, float)) or not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError(f"weight_decay must be non-negative finite float, got {self.weight_decay}")

        # Batch size
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {self.batch_size}")

        # Max epochs
        if isinstance(self.max_epochs, bool) or not isinstance(self.max_epochs, int) or self.max_epochs <= 0:
            raise ValueError(f"max_epochs must be a positive integer, got {self.max_epochs}")

        # Patience
        if isinstance(self.patience, bool) or not isinstance(self.patience, int) or self.patience <= 0:
            raise ValueError(f"patience must be a positive integer, got {self.patience}")

        # Min delta
        if isinstance(self.min_delta, bool) or not isinstance(self.min_delta, (int, float)) or not math.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError(f"min_delta must be non-negative finite float, got {self.min_delta}")

        # Branches
        if not isinstance(self.branches, (list, tuple)) or len(self.branches) == 0:
            raise ValueError("branches must be a non-empty list of branch names")
        for b in self.branches:
            if b not in VALID_BRANCHES:
                raise ValueError(f"Invalid branch '{b}'. Allowed branches: {sorted(VALID_BRANCHES)}")
        if len(set(self.branches)) != len(self.branches):
            raise ValueError("branches must not contain duplicates")

        # Training seeds
        if not isinstance(self.training_seeds, (list, tuple)) or len(self.training_seeds) == 0:
            raise ValueError("training_seeds must be a non-empty list of integer seeds")
        for s in self.training_seeds:
            if isinstance(s, bool) or not isinstance(s, int) or not 0 <= s < 2**32:
                raise ValueError(f"Each training seed must be an integer in [0, 2**32), got {s}")
        if len(set(self.training_seeds)) != len(self.training_seeds):
            raise ValueError("training_seeds must not contain duplicates")

        # Device
        if not isinstance(self.device, str):
            raise ValueError("device must be a string")
        dev = self.device.lower().strip()
        if dev not in VALID_DEVICES:
            raise ValueError(f"Invalid device '{self.device}'. Allowed: {sorted(VALID_DEVICES)}")
        self.device = dev

        # Num workers
        if isinstance(self.num_workers, bool) or not isinstance(self.num_workers, int) or self.num_workers < 0:
            raise ValueError(f"num_workers must be a non-negative integer, got {self.num_workers}")

        # Model architecture
        if isinstance(self.conv1_channels, bool) or not isinstance(self.conv1_channels, int) or self.conv1_channels <= 0:
            raise ValueError(f"conv1_channels must be positive integer, got {self.conv1_channels}")
        if isinstance(self.conv1_kernel, bool) or not isinstance(self.conv1_kernel, int) or self.conv1_kernel <= 0:
            raise ValueError(f"conv1_kernel must be positive integer, got {self.conv1_kernel}")
        if isinstance(self.conv2_channels, bool) or not isinstance(self.conv2_channels, int) or self.conv2_channels <= 0:
            raise ValueError(f"conv2_channels must be positive integer, got {self.conv2_channels}")
        if isinstance(self.conv2_kernel, bool) or not isinstance(self.conv2_kernel, int) or self.conv2_kernel <= 0:
            raise ValueError(f"conv2_kernel must be positive integer, got {self.conv2_kernel}")
        if self.conv1_kernel % 2 == 0 or self.conv2_kernel % 2 == 0:
            raise ValueError("Convolution kernels must be odd to preserve sequence length")
        if isinstance(self.fc1_units, bool) or not isinstance(self.fc1_units, int) or self.fc1_units <= 0:
            raise ValueError(f"fc1_units must be positive integer, got {self.fc1_units}")
        if isinstance(self.dropout_rate, bool) or not isinstance(self.dropout_rate, (int, float)) or not (0.0 <= float(self.dropout_rate) < 1.0):
            raise ValueError(f"dropout_rate must be in [0.0, 1.0), got {self.dropout_rate}")

    def to_dict(self) -> Dict[str, Any]:
        """Convert config dataclass to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> TrainConfig:
        """Construct TrainConfig from a dictionary with validation of unknown keys."""
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        unknown = set(data.keys()) - valid_keys
        if unknown:
            raise ValueError(f"Unknown config parameters: {sorted(unknown)}")
        return cls(**data)

    @classmethod
    def from_json(cls, path: str | Path) -> TrainConfig:
        """Load and validate configuration from a JSON file."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Configuration file not found: {p}")
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Configuration file {p} does not contain a JSON object")
        return cls.from_dict(data)

    def to_json(self, path: str | Path) -> None:
        """Save configuration to a JSON file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
