"""
Configuration module for baseband OFDM simulation.

References:
- docs/specifications/ofdm_build_prompt.md (Section 2, 3)
- docs/thesis/text/1_1.md, 1_2.md
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass
class OFDMConfig:
    """Configuration dataclass for baseband OFDM physical layer simulation.

    Attributes:
        schema_version: Version of configuration schema.
        description: Brief description of configuration.
        modulations: List of supported modulation schemes ('QPSK', '16QAM', '64QAM').
        nfft: Number of FFT bins (default 64). Must be positive power of 2.
        cp_length: Cyclic prefix length in samples (default 16). Must be >= 0.
        num_payload_symbols: Number of payload OFDM symbols per frame (default 2).
        preamble_type: Type of preamble ('bpsk_fixed').
        preamble_seed: Seed for deterministic fixed BPSK preamble generation.
        fft_norm: FFT normalization convention ('ortho' for orthonormal FFT/IFFT).
        channel_types: Channel models to simulate ('awgn', 'rayleigh').
        num_taps: Number of channel taps for multipath FIR channel (default 8).
        pdp: Power delay profile ('uniform').
        snr_db_range: List of SNR values in dB for simulation/dataset.
        demo_snr_db: Subset of SNR values for quick demo verification.
        zf_epsilon: Regularization parameter for Zero-Forcing channel equalizer.
        norm_epsilon: Small epsilon to prevent division by zero in RMS window normalization.
        seed: Master random seed for reproducibility.
        split_ratios: Proportions for frame-level dataset splitting {'train', 'val', 'test'}.
        allow_isi: If False, enforces cp_length >= num_taps - 1 for multipath channels.
        payload_window_length: Total useful samples in payload (nfft * num_payload_symbols = 128).
    """

    schema_version: str = "1.0.0"
    description: str = "Baseline simplified OFDM configuration"
    modulations: List[str] = field(default_factory=lambda: ["QPSK", "16QAM", "64QAM"])
    nfft: int = 64
    cp_length: int = 16
    num_payload_symbols: int = 2
    preamble_type: str = "bpsk_fixed"
    preamble_seed: int = 42
    fft_norm: str = "ortho"
    channel_types: List[str] = field(default_factory=lambda: ["awgn", "rayleigh"])
    num_taps: int = 8
    pdp: str = "uniform"
    snr_db_range: List[float] = field(
        default_factory=lambda: [-10.0, -8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0]
    )
    demo_snr_db: List[float] = field(default_factory=lambda: [0.0, 10.0, 20.0])
    zf_epsilon: float = 1e-6
    norm_epsilon: float = 1e-12
    seed: int = 2026
    split_ratios: Dict[str, float] = field(
        default_factory=lambda: {"train": 0.70, "val": 0.15, "test": 0.15}
    )
    allow_isi: bool = False
    payload_window_length: int = 128

    def __post_init__(self) -> None:
        """Validate configuration parameters immediately after initialization."""
        self.validate()

    @property
    def samples_per_symbol(self) -> int:
        """Total time-domain samples per OFDM symbol including cyclic prefix."""
        return self.nfft + self.cp_length

    @property
    def total_frame_samples(self) -> int:
        """Total transmitted time-domain samples per frame (1 preamble + N payload symbols)."""
        return (1 + self.num_payload_symbols) * self.samples_per_symbol

    def validate(self) -> None:
        """Validate configuration parameters and constraints.

        Raises:
            ValueError: If any parameter violates physical or structural constraints.
        """
        # Validate Nfft
        if isinstance(self.nfft, bool) or not isinstance(self.nfft, int) or self.nfft <= 0:
            raise ValueError(f"nfft must be a positive integer, got {self.nfft}")
        if (self.nfft & (self.nfft - 1)) != 0:
            raise ValueError(f"nfft must be a power of 2, got {self.nfft}")

        # Validate CP length
        if isinstance(self.cp_length, bool) or not isinstance(self.cp_length, int) or self.cp_length < 0:
            raise ValueError(f"cp_length must be a non-negative integer, got {self.cp_length}")
        if self.cp_length > self.nfft:
            raise ValueError(
                f"cp_length ({self.cp_length}) cannot exceed nfft ({self.nfft})"
            )

        # Validate num_payload_symbols
        if (
            isinstance(self.num_payload_symbols, bool)
            or not isinstance(self.num_payload_symbols, int)
            or self.num_payload_symbols <= 0
        ):
            raise ValueError(f"num_payload_symbols must be a positive integer, got {self.num_payload_symbols}")

        # Validate payload window length consistency
        expected_window = self.nfft * self.num_payload_symbols
        if (
            isinstance(self.payload_window_length, bool)
            or not isinstance(self.payload_window_length, int)
            or self.payload_window_length != expected_window
        ):
            raise ValueError(
                f"payload_window_length ({self.payload_window_length}) does not match "
                f"nfft * num_payload_symbols ({expected_window})"
            )

        # Validate modulations
        if not isinstance(self.modulations, list) or len(self.modulations) == 0:
            raise ValueError("modulations must be a non-empty list")
        valid_mods = {"QPSK", "16QAM", "64QAM"}
        for mod in self.modulations:
            if mod not in valid_mods:
                raise ValueError(f"Unsupported modulation: {mod}. Valid modulations are: {sorted(valid_mods)}")
        if len(set(self.modulations)) != len(self.modulations):
            raise ValueError(f"modulations must not contain duplicates, got {self.modulations}")

        # Validate channel types
        if not isinstance(self.channel_types, list) or len(self.channel_types) == 0:
            raise ValueError("channel_types must be a non-empty list")
        valid_chans = {"awgn", "rayleigh"}
        for ch in self.channel_types:
            if ch not in valid_chans:
                raise ValueError(f"Unsupported channel type: {ch}. Valid channels are: {sorted(valid_chans)}")
        if len(set(self.channel_types)) != len(self.channel_types):
            raise ValueError(f"channel_types must not contain duplicates, got {self.channel_types}")

        # Validate preamble and PDP
        if self.preamble_type != "bpsk_fixed":
            raise ValueError(f"Unsupported preamble_type: {self.preamble_type}. Only 'bpsk_fixed' is supported.")
        if isinstance(self.preamble_seed, bool) or not isinstance(self.preamble_seed, int):
            raise ValueError(f"preamble_seed must be an integer, got {self.preamble_seed}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError(f"seed must be an integer, got {self.seed}")

        # Validate multipath vs CP length constraint
        if isinstance(self.num_taps, bool) or not isinstance(self.num_taps, int) or self.num_taps <= 0:
            raise ValueError(f"num_taps must be a positive integer, got {self.num_taps}")
        if self.pdp != "uniform":
            raise ValueError(f"Unsupported pdp: {self.pdp}. Only 'uniform' is supported.")
        if "rayleigh" in self.channel_types:
            max_delay = self.num_taps - 1
            if self.cp_length < max_delay and not self.allow_isi:
                raise ValueError(
                    f"CP length ({self.cp_length}) is shorter than max delay ({max_delay}) "
                    f"for {self.num_taps}-tap channel. Set allow_isi=True if intentionally simulating ISI."
                )

        # Validate FFT norm (locked to 'ortho' in baseline to preserve reference power P_tx = 1.0)
        if self.fft_norm != "ortho":
            raise ValueError(
                f"Unsupported fft_norm: '{self.fft_norm}'. Baseline requires fft_norm='ortho' to preserve "
                "unit reference transmit power and H_true conventions."
            )

        # Validate epsilons
        if (
            isinstance(self.zf_epsilon, bool)
            or not isinstance(self.zf_epsilon, (int, float))
            or not math.isfinite(float(self.zf_epsilon))
            or float(self.zf_epsilon) < 0.0
        ):
            raise ValueError(f"zf_epsilon must be a finite non-negative number, got {self.zf_epsilon}")
        if (
            isinstance(self.norm_epsilon, bool)
            or not isinstance(self.norm_epsilon, (int, float))
            or not math.isfinite(float(self.norm_epsilon))
            or float(self.norm_epsilon) <= 0.0
        ):
            raise ValueError(f"norm_epsilon must be a finite positive number, got {self.norm_epsilon}")

        # Validate SNR lists
        for list_name, snr_vals in [("snr_db_range", self.snr_db_range), ("demo_snr_db", self.demo_snr_db)]:
            if not isinstance(snr_vals, list) or len(snr_vals) == 0:
                raise ValueError(f"{list_name} must be a non-empty list of finite numbers")
            for v in snr_vals:
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                    raise ValueError(f"{list_name} contains invalid SNR value: {v}")

        # Validate split ratios
        if not isinstance(self.split_ratios, dict) or set(self.split_ratios.keys()) != {"train", "val", "test"}:
            raise ValueError(
                f"split_ratios must contain exactly keys 'train', 'val', 'test', got {list(self.split_ratios.keys()) if isinstance(self.split_ratios, dict) else type(self.split_ratios)}"
            )
        for k, val in self.split_ratios.items():
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                or float(val) < 0.0
                or float(val) > 1.0
            ):
                raise ValueError(f"split_ratios['{k}'] must be a finite number in [0.0, 1.0], got {val}")
        total_ratio = sum(float(v) for v in self.split_ratios.values())
        if abs(total_ratio - 1.0) > 1e-6:
            raise ValueError(f"split_ratios must sum to 1.0, got {total_ratio}")

    def to_dict(self) -> dict:
        """Convert configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict, strict: bool = True) -> OFDMConfig:
        """Create OFDMConfig instance from dictionary.

        Args:
            data: Configuration dictionary.
            strict: If True, raises ValueError on unknown keys instead of silently ignoring them.
        """
        if not isinstance(data, dict):
            raise ValueError("Configuration data must be a JSON object / dictionary")
        valid_fields = set(cls.__dataclass_fields__.keys())
        if strict:
            unknown_keys = set(data.keys()) - valid_fields
            if unknown_keys:
                raise ValueError(f"Unknown configuration keys: {sorted(unknown_keys)}")
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    def to_json(self, file_path: str | Path, indent: int = 2) -> None:
        """Save configuration to JSON file."""
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=indent)

    @classmethod
    def from_json(cls, file_path: str | Path, strict: bool = True) -> OFDMConfig:
        """Load configuration from JSON file."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data, strict=strict)

