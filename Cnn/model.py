"""
Baseline 1D CNN Architecture and Inference API for Modulation Recognition.

This module implements:
- 1D CNN model processing 2-channel I/Q tensors of shape (batch_size, 2, L).
- Layer-by-layer shape transformations and parameter counting.
- Direct logits output without Softmax (Softmax computed only for inference).
- Comprehensive inference helper and latency benchmarking functions.

Shape Progression:
------------------
Let N_b = batch_size, L = window length (e.g., 128 samples):
1. Input:                  (N_b, 2, L)       [Channel 0: In-phase I, Channel 1: Quadrature Q]
2. Conv1d(2->64, k=7, p=3):(N_b, 64, L)      [L_out = floor((L + 2*3 - 7)/1) + 1 = L]
3. ReLU:                   (N_b, 64, L)
4. Conv1d(64->128, k=5 , p=2):(N_b, 128, L)   [L_out = floor((L + 2*2 - 5)/1) + 1 = L]
5. ReLU:                   (N_b, 128, L)
6. AdaptiveAvgPool1d(1):   (N_b, 128, 1)     [Averages across time/frequency dimension L -> 1]
7. Flatten(start_dim=1):   (N_b, 128)
8. Linear(128 -> 64):      (N_b, 64)
9. ReLU:                   (N_b, 64)
10. Dropout(p=0.3):        (N_b, 64)         [Active during training only]
11. Linear(64 -> K):       (N_b, K)          [K logits, one per modulation class]

References:
- docs/specifications/cnn_build_prompt.md (Section 4, 7)
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


VALID_ARCHITECTURES = {"multiscale_rescnn1d", "legacy_cnn1d", "se_rescnn1d"}


def _norm_groups(channels: int) -> int:
    """Choose largest group count <= 8 dividing `channels` cleanly."""
    for g in (8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class MultiScaleResBlock1D(nn.Module):
    """Sionna-inspired 1D residual block combining pointwise (k=1) and local (k=kernel) paths."""

    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        pad = (kernel_size - 1) // 2
        half = channels // 2
        groups = _norm_groups(channels)
        self.pw1 = nn.Conv1d(channels, half, kernel_size=1, bias=False)
        self.loc1 = nn.Conv1d(channels, channels - half, kernel_size=kernel_size, padding=pad, bias=False)
        self.gn1 = nn.GroupNorm(groups, channels)
        self.act1 = nn.GELU()
        self.pw2 = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.gn2 = nn.GroupNorm(groups, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.pw1(x), self.loc1(x)], dim=1)
        h = self.act1(self.gn1(h))
        h = self.gn2(self.pw2(h))
        return x + h


class DualMomentPool1d(nn.Module):
    """Length-invariant statistical pooling computing per-channel [Mean, Std] over L."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=-1, keepdim=True)
        std = torch.sqrt(x.var(dim=-1, unbiased=False, keepdim=True) + 1e-6)
        return torch.cat([mu, std], dim=1)


class CNN1D(nn.Module):
    """1D Convolutional Neural Network for OFDM Modulation Recognition.

    Supports:
    - `se_rescnn1d` (default): Three SE residual blocks and four-moment pooling.
    - `multiscale_rescnn1d`: Outlier-robust I/Q stem + Multi-Scale Residual
      blocks (k=1 pointwise + k=conv_kernel local context with GroupNorm) + Dual-Moment
      global pooling (Mean + Std), length-invariant across arbitrary window lengths L.
    - `legacy_cnn1d`: Original 2-layer Conv1d + AdaptiveAvgPool1d architecture retained
      for backward compatibility with earlier saved checkpoints.
    """

    def __init__(
        self,
        num_classes: int = 3,
        in_channels: int = 2,
        conv1_channels: int = 64,
        conv1_kernel: int = 7,
        conv2_channels: int = 128,
        conv2_kernel: int = 5,
        fc1_units: int = 64,
        dropout_rate: float = 0.3,
        architecture: str = "se_rescnn1d",
        moment_version: str = "signed",
    ) -> None:
        super().__init__()

        if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes <= 0:
            raise ValueError(f"num_classes must be positive, got {num_classes}")
        if isinstance(in_channels, bool) or not isinstance(in_channels, int) or in_channels != 2:
            raise ValueError(f"in_channels must be 2 for (I, Q), got {in_channels}")
        for name, value in (("conv1_channels", conv1_channels), ("conv2_channels", conv2_channels),
                            ("conv1_kernel", conv1_kernel), ("conv2_kernel", conv2_kernel),
                            ("fc1_units", fc1_units)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value}")
        if conv1_kernel % 2 == 0 or conv2_kernel % 2 == 0:
            raise ValueError("Convolution kernels must be odd to preserve sequence length")
        if isinstance(dropout_rate, bool) or not isinstance(dropout_rate, (int, float)) or not 0 <= dropout_rate < 1:
            raise ValueError("dropout_rate must be in [0, 1)")
        if architecture not in VALID_ARCHITECTURES:
            raise ValueError(f"Unsupported architecture '{architecture}', expected one of {sorted(VALID_ARCHITECTURES)}")

        self.architecture = architecture
        if moment_version not in {'signed', 'absolute'}:
            raise ValueError('Unsupported moment version')
        self.moment_version = moment_version
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.conv1_channels = conv1_channels
        self.conv1_kernel = conv1_kernel
        self.conv2_channels = conv2_channels
        self.conv2_kernel = conv2_kernel
        self.fc1_units = fc1_units
        self.dropout_rate = dropout_rate

        if architecture == 'se_rescnn1d':
            from Cnn.se_model import SEResBlock1D, QuadMomentPool1d
            self.conv1_channels, self.conv2_channels, self.fc1_units = 128, 256, 128
            self.conv1 = nn.Conv1d(6, 128, 1)
            self.stem_refine = nn.Sequential(nn.GroupNorm(8, 128), nn.GELU())
            self.res1 = SEResBlock1D(128, 128)
            self.res2 = nn.Sequential(SEResBlock1D(128, 192), SEResBlock1D(192, 256))
            self.relu1, self.relu2 = nn.Identity(), nn.Identity()
            self.pool = QuadMomentPool1d(moment_version)
            self.flatten = nn.Flatten(1)
            self.pool_norm = nn.BatchNorm1d(1024, momentum=.05)
            self.fc1 = nn.Linear(1024, 128)
            self.fc_norm, self.relu3 = nn.LayerNorm(128), nn.GELU()
            self.dropout, self.fc2 = nn.Dropout(dropout_rate), nn.Linear(128, num_classes)
            nn.init.zeros_(self.fc2.bias)
            return

        if architecture == "legacy_cnn1d":
            pad1 = (conv1_kernel - 1) // 2
            self.conv1 = nn.Conv1d(in_channels, conv1_channels, kernel_size=conv1_kernel, stride=1, padding=pad1)
            self.relu1 = nn.ReLU()
            pad2 = (conv2_kernel - 1) // 2
            self.conv2 = nn.Conv1d(conv1_channels, conv2_channels, kernel_size=conv2_kernel, stride=1, padding=pad2)
            self.relu2 = nn.ReLU()
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.flatten = nn.Flatten(start_dim=1)
            self.fc1 = nn.Linear(conv2_channels, fc1_units)
            self.relu3 = nn.ReLU()
            self.dropout = nn.Dropout(p=dropout_rate)
            self.fc2 = nn.Linear(fc1_units, num_classes)
        else:
            g1, g2 = _norm_groups(conv1_channels), _norm_groups(conv2_channels)
            # Pointwise stem on [I, Q, I_rob, Q_rob, r_rob, p_rob] preserves constellation rings & 4th-order moments
            self.conv1 = nn.Conv1d(6, conv1_channels, kernel_size=1)
            self.stem_refine = nn.Sequential(
                nn.GroupNorm(g1, conv1_channels),
                nn.GELU(),
                nn.Conv1d(conv1_channels, conv1_channels, kernel_size=1, bias=False),
                nn.GroupNorm(g1, conv1_channels),
                nn.GELU(),
            )
            self.res1 = MultiScaleResBlock1D(conv1_channels, kernel_size=conv1_kernel)
            self.relu1 = nn.GELU()

            self.conv2 = nn.Conv1d(conv1_channels, conv2_channels, kernel_size=1, bias=False)
            self.stage2_norm = nn.Sequential(
                nn.GroupNorm(g2, conv2_channels),
                nn.GELU(),
            )
            self.res2 = MultiScaleResBlock1D(conv2_channels, kernel_size=conv2_kernel)
            self.relu2 = nn.GELU()

            self.pool = DualMomentPool1d()
            self.flatten = nn.Flatten(start_dim=1)
            self.pool_norm = nn.BatchNorm1d(conv2_channels * 2, momentum=0.05)

            self.fc1 = nn.Linear(conv2_channels * 2, fc1_units)
            self.fc_norm = nn.LayerNorm(fc1_units)
            self.relu3 = nn.GELU()
            self.dropout = nn.Dropout(p=dropout_rate)
            self.fc2 = nn.Linear(fc1_units, num_classes)
            nn.init.zeros_(self.fc2.bias)

    @staticmethod
    def _build_iq_features(x: torch.Tensor) -> torch.Tensor:
        """Build 6-channel outlier-robust pointwise I/Q & power features purely from (B, 2, L)."""
        i_ch, q_ch = x[:, 0:1, :], x[:, 1:2, :]
        r = torch.sqrt(i_ch * i_ch + q_ch * q_ch + 1e-8)
        m1 = r.mean(dim=-1, keepdim=True) + 1e-6
        r_clip = torch.minimum(r, 2.5 * m1)
        rob_scale = torch.sqrt(torch.mean(r_clip * r_clip, dim=-1, keepdim=True) + 1e-6)
        i_rob = torch.clamp(i_ch / rob_scale, -4.0, 4.0)
        q_rob = torch.clamp(q_ch / rob_scale, -4.0, 4.0)
        r_rob = torch.clamp(r / rob_scale, 0.0, 4.0)
        p_rob = r_rob * r_rob - 1.0
        return torch.cat([i_ch, q_ch, i_rob, q_rob, r_rob, p_rob], dim=1)

    def _forward_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.architecture == 'se_rescnn1d':
            h1 = self.relu1(self.res1(self.stem_refine(self.conv1(self._build_iq_features(x)))))
            h2 = self.relu2(self.res2(h1))
            h3 = self.pool(h2)
            h4 = self.flatten(h3)
            if h4.shape[0] > 1 or not self.training:
                h4 = self.pool_norm(h4)
            return h1, h2, h3, h4, self.relu3(self.fc_norm(self.fc1(h4)))
        if self.architecture == "legacy_cnn1d":
            h1 = self.relu1(self.conv1(x))
            h2 = self.relu2(self.conv2(h1))
            h3 = self.pool(h2)
            h4 = self.flatten(h3)
            h5 = self.relu3(self.fc1(h4))
            return h1, h2, h3, h4, h5

        feat = self._build_iq_features(x)
        s1 = self.stem_refine(self.conv1(feat))
        h1 = self.relu1(self.res1(s1))
        s2 = self.stage2_norm(self.conv2(h1))
        h2 = self.relu2(self.res2(s2))
        h3 = self.pool(h2)
        h4 = self.flatten(h3)
        if h4.shape[0] > 1 or not self.training:
            h4 = self.pool_norm(h4)
        h5 = self.relu3(self.fc_norm(self.fc1(h4)))
        return h1, h2, h3, h4, h5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass from (batch_size, 2, L) normalized I/Q tensor to raw logits (batch_size, num_classes)."""
        if x.ndim != 3 or x.shape[1] != self.in_channels or x.shape[0] == 0 or x.shape[2] == 0:
            raise ValueError(
                f"Input tensor must have shape (batch_size, {self.in_channels}, L), got {tuple(x.shape)}"
            )
        _, _, _, _, h5 = self._forward_features(x)
        return self.fc2(self.dropout(h5))

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_layer_shapes(self, batch_size: int = 1, seq_len: int = 128) -> List[Tuple[str, Tuple[int, ...]]]:
        """Trace and report output shapes at each stage."""
        shapes = [("input", (batch_size, self.in_channels, seq_len))]
        parameter = next(self.parameters())
        dummy = torch.zeros((batch_size, self.in_channels, seq_len), dtype=parameter.dtype, device=parameter.device)

        with torch.no_grad():
            h1, h2, h3, h4, h5 = self._forward_features(dummy)
            shapes.append(("conv1_relu", tuple(h1.shape)))
            shapes.append(("conv2_relu", tuple(h2.shape)))
            shapes.append(("adaptive_pool1d", tuple(h3.shape)))
            shapes.append(("flatten", tuple(h4.shape)))
            shapes.append(("fc1_relu", tuple(h5.shape)))
            h6 = self.fc2(h5)
            shapes.append(("logits", tuple(h6.shape)))

        return shapes


def normalize_raw_iq(
    z: Union[np.ndarray, torch.Tensor],
    norm_epsilon: float = 1e-12,
) -> np.ndarray:
    """Explicit helper to convert raw complex or raw I/Q samples into an RMS-normalized (2, L) tensor.

    WARNING:
    Do NOT call this function if your data is already loaded from the OFDM dataset,
    as dataset tensors are ALREADY RMS normalized. Double normalization alters energy scales!

    Args:
        z: Complex array of length L, or real array of shape (2, L).
        norm_epsilon: Epsilon to prevent division by zero.

    Returns:
        float32 numpy array of shape (2, L) with unit RMS energy.
    """
    if isinstance(norm_epsilon, bool) or not isinstance(norm_epsilon, (int, float)) or not math.isfinite(norm_epsilon) or norm_epsilon <= 0:
        raise ValueError("norm_epsilon must be a positive finite number")
    if isinstance(z, torch.Tensor):
        z_np = z.detach().cpu().numpy()
    else:
        z_np = np.asarray(z)

    if z_np.size == 0 or not np.all(np.isfinite(z_np)):
        raise ValueError("Raw I/Q samples must be non-empty and finite")
    # Promote before squaring: quantized int16 and large float32 samples can overflow.
    z_np = z_np.astype(np.complex128 if np.iscomplexobj(z_np) else np.float64)
    if np.iscomplexobj(z_np):
        if z_np.ndim != 1:
            raise ValueError(f"Complex array must be 1D, got shape {z_np.shape}")
        power = np.mean(np.abs(z_np) ** 2)
        scale = np.sqrt(power + norm_epsilon)
        z_norm = z_np / scale
        out = np.empty((2, len(z_np)), dtype=np.float32)
        out[0, :] = np.real(z_norm).astype(np.float32)
        out[1, :] = np.imag(z_norm).astype(np.float32)
        return out
    else:
        if z_np.ndim != 2 or z_np.shape[0] != 2:
            raise ValueError(f"Real I/Q array must have shape (2, L), got {z_np.shape}")
        # Power is mean(I^2 + Q^2)
        power = np.mean(z_np[0] ** 2 + z_np[1] ** 2)
        scale = np.sqrt(power + norm_epsilon)
        out = (z_np / scale).astype(np.float32)
        return out


def predict(
    model: nn.Module,
    x: Union[np.ndarray, torch.Tensor],
    class_names: Optional[Sequence[str]] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> Dict[str, Any]:
    """Inference API for single sample or batch.

    DATA CONTRACT:
    The input tensor x MUST ALREADY be RMS normalized to unit power (as generated
    by the OFDM simulation). If raw unnormalized samples are provided, call
    `normalize_raw_iq(z)` first.

    Args:
        model: Trained CNN1D model.
        x: Array or Tensor of shape (2, L) or (batch_size, 2, L).
        class_names: Optional list of class names ordered by class index [0..K-1].
        device: Device to run inference on. If None, uses model's current device.

    Returns:
        Dictionary with:
        - predicted_indices: np.ndarray of shape (batch_size,) with int class indices.
        - predicted_classes: List of str class names (if class_names provided, else indices).
        - probabilities: np.ndarray of shape (batch_size, K) with Softmax probabilities.
    """
    if isinstance(x, np.ndarray):
        if np.iscomplexobj(x):
            raise ValueError("predict expects two real I/Q channels; call normalize_raw_iq for raw complex samples")
        t_x = torch.from_numpy(np.ascontiguousarray(x))
    elif isinstance(x, torch.Tensor):
        if x.is_complex():
            raise ValueError("predict expects two real I/Q channels; call normalize_raw_iq for raw complex samples")
        t_x = x
    else:
        raise TypeError(f"Input must be numpy array or torch tensor, got {type(x)}")

    is_single_sample = False
    if t_x.ndim == 2:
        if t_x.shape[0] != 2:
            raise ValueError(f"Single sample shape must be (2, L), got {tuple(t_x.shape)}")
        t_x = t_x.unsqueeze(0)  # (1, 2, L)
        is_single_sample = True
    elif t_x.ndim == 3:
        if t_x.shape[1] != 2:
            raise ValueError(f"Batch shape must be (batch_size, 2, L), got {tuple(t_x.shape)}")
    else:
        raise ValueError(f"Expected 2D or 3D tensor, got {tuple(t_x.shape)}")
    if t_x.shape[0] == 0 or t_x.shape[-1] == 0 or not torch.isfinite(t_x).all():
        raise ValueError("Input I/Q tensor must be non-empty and finite")

    parameter = next(model.parameters())
    original_device = parameter.device
    was_training = model.training
    if device is None:
        target_device = original_device
    else:
        target_device = torch.device(device)

    t_x = t_x.to(device=target_device, dtype=parameter.dtype)
    try:
        model.to(target_device)
        model.eval()
        with torch.inference_mode():
            logits = model(t_x)
            if logits.ndim != 2 or logits.shape[0] != t_x.shape[0] or not torch.isfinite(logits).all():
                raise FloatingPointError("Model returned invalid or non-finite logits")
            if class_names is not None:
                if len(class_names) != logits.shape[1] or len(set(class_names)) != len(class_names):
                    raise ValueError("class_names must contain one unique name per output class")
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            pred_indices = np.argmax(probs, axis=-1)
    finally:
        model.to(original_device)
        model.train(was_training)

    if class_names is not None:
        pred_labels = [class_names[idx] for idx in pred_indices]
    else:
        pred_labels = [str(idx) for idx in pred_indices]

    if is_single_sample:
        return {
            "predicted_index": int(pred_indices[0]),
            "predicted_class": pred_labels[0],
            "probabilities": probs[0],
        }
    else:
        return {
            "predicted_indices": pred_indices,
            "predicted_classes": pred_labels,
            "probabilities": probs,
        }


def benchmark_latency(
    model: nn.Module,
    input_shape: Tuple[int, int] = (2, 128),
    batch_size: int = 1,
    device: Union[str, torch.device] = "cpu",
    num_warmup: int = 20,
    num_runs: int = 100,
) -> Dict[str, Any]:
    """Measure inference latency and parameter count of the CNN forward pass.

    NOTE ON TIMING SCOPE:
    This measurement strictly benchmarks the neural network forward pass (CNN latency).
    It DOES NOT include signal processing pipeline steps (Cyclic Prefix removal,
    FFT transform, Least-Squares estimation, Zero-Forcing equalization, or RMS normalization).

    Args:
        model: CNN model to benchmark.
        input_shape: Input spatial dimensions (channels, L), default (2, 128).
        batch_size: Batch size for latency test.
        device: Device to execute benchmark.
        num_warmup: Warm-up passes.
        num_runs: Timed inference iterations.

    Returns:
        Dictionary containing parameter counts and latency statistics in milliseconds.
    """
    if isinstance(num_runs, bool) or not isinstance(num_runs, int) or num_runs <= 0:
        raise ValueError("num_runs must be a positive integer")
    if isinstance(num_warmup, bool) or not isinstance(num_warmup, int) or num_warmup < 0:
        raise ValueError("num_warmup must be a non-negative integer")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    dev = torch.device(device)
    parameter = next(model.parameters())
    original_device, was_training = parameter.device, model.training
    try:
        model.to(dev)
        model.eval()
        dummy_input = torch.randn((batch_size, *input_shape), dtype=parameter.dtype, device=dev)
        is_cuda = dev.type == "cuda"

        with torch.inference_mode():
            for _ in range(num_warmup):
                _ = model(dummy_input)
            if is_cuda:
                torch.cuda.synchronize(dev)

            latencies_ms: List[float] = []
            for _ in range(num_runs):
                if is_cuda:
                    torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                _ = model(dummy_input)
                if is_cuda:
                    torch.cuda.synchronize(dev)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        lat_arr = np.array(latencies_ms)
        return {
            "device": str(dev),
            "batch_size": batch_size,
            "input_shape": (batch_size, *input_shape),
            "num_params": model.count_parameters() if hasattr(model, "count_parameters") else sum(p.numel() for p in model.parameters()),
            "latency_mean_ms": float(np.mean(lat_arr)),
            "latency_std_ms": float(np.std(lat_arr)),
            "latency_p50_ms": float(np.percentile(lat_arr, 50)),
            "latency_p95_ms": float(np.percentile(lat_arr, 95)),
            "latency_p99_ms": float(np.percentile(lat_arr, 99)),
            "num_runs": num_runs,
            "scope_note": "Inference latency of CNN forward pass only; excludes CP removal, FFT, estimation, equalization, and RMS normalization.",
        }
    finally:
        model.to(original_device)
        model.train(was_training)


def benchmark_branch_pipeline_latency(
    model: nn.Module,
    branch: str,
    ofdm_config: Optional[Any] = None,
    device: Union[str, torch.device] = "cpu",
    num_warmup: int = 10,
    num_runs: int = 50,
) -> Dict[str, Any]:
    """Benchmark both CNN-only latency and end-to-end branch latency from an aligned Rx frame.

    Branch scope (matching Thesis Chapter 2, Table 2.14):
    - Branch A: Disassemble/discard CP -> RMS normalize -> tensor -> CNN -> argmax.
    - Branch B: Disassemble/discard CP -> orthonormal FFT -> RMS normalize -> tensor -> CNN -> argmax.
    - Branch C: Disassemble/discard CP -> FFT (preamble + payload) -> LS channel estimation
                -> regularized ZF equalization -> RMS normalize -> tensor -> CNN -> argmax.
    """
    from ofdm.channel import apply_channel
    from ofdm.config import OFDMConfig
    from ofdm.dataset import normalize_window_rms
    from ofdm.receiver import disassemble_frame, ofdm_demodulate, process_rx_frame
    from ofdm.transmitter import generate_preamble, generate_tx_frame

    if branch not in {"A", "B", "C"}:
        raise ValueError(f"branch must be 'A', 'B', or 'C', got {branch}")
    if isinstance(num_runs, bool) or not isinstance(num_runs, int) or num_runs <= 0:
        raise ValueError("num_runs must be a positive integer")
    if isinstance(num_warmup, bool) or not isinstance(num_warmup, int) or num_warmup < 0:
        raise ValueError("num_warmup must be a non-negative integer")

    cfg = ofdm_config if isinstance(ofdm_config, OFDMConfig) else OFDMConfig()
    L = cfg.payload_window_length

    # 1. Measure CNN-only forward pass first
    cnn_stats = benchmark_latency(
        model=model,
        input_shape=(2, L),
        batch_size=1,
        device=device,
        num_warmup=num_warmup,
        num_runs=num_runs,
    )

    # 2. Prepare one deterministic aligned received frame outside timed loop
    rng = np.random.default_rng(cfg.seed)
    known_preamble = generate_preamble(cfg.nfft, seed=cfg.preamble_seed)
    mod_name = cfg.modulations[0]
    ch_name = "rayleigh" if "rayleigh" in cfg.channel_types else cfg.channel_types[0]
    tx_sig, _, _, _ = generate_tx_frame(
        mod_type=mod_name,
        nfft=cfg.nfft,
        cp_length=cfg.cp_length,
        num_payload_symbols=cfg.num_payload_symbols,
        rng=rng,
        preamble_seed=cfg.preamble_seed,
        norm=cfg.fft_norm,
    )
    rx_sig, _, _ = apply_channel(
        tx_signal=tx_sig,
        channel_type=ch_name,
        snr_db=10.0,
        num_taps=cfg.num_taps,
        pdp=cfg.pdp,
        chan_rng=rng,
        noise_rng=rng,
    )

    dev = torch.device(device)
    parameter = next(model.parameters())
    original_device, was_training = parameter.device, model.training
    param_dtype = parameter.dtype
    is_cuda = dev.type == "cuda"

    def _run_once() -> int:
        if branch == "A":
            _, payload_time = disassemble_frame(
                rx_sig, nfft=cfg.nfft, cp_length=cfg.cp_length, num_payload_symbols=cfg.num_payload_symbols
            )
            raw_vec = payload_time.reshape(-1)
        elif branch == "B":
            _, payload_time = disassemble_frame(
                rx_sig, nfft=cfg.nfft, cp_length=cfg.cp_length, num_payload_symbols=cfg.num_payload_symbols
            )
            raw_vec = ofdm_demodulate(payload_time, norm=cfg.fft_norm).reshape(-1)
        else:
            _, _, raw_vec, _ = process_rx_frame(
                rx_signal=rx_sig,
                known_preamble_freq=known_preamble,
                nfft=cfg.nfft,
                cp_length=cfg.cp_length,
                num_payload_symbols=cfg.num_payload_symbols,
                zf_epsilon=cfg.zf_epsilon,
                norm=cfg.fft_norm,
            )
        iq_2d, _ = normalize_window_rms(raw_vec, norm_epsilon=cfg.norm_epsilon)
        t_x = torch.from_numpy(iq_2d).unsqueeze(0).to(device=dev, dtype=param_dtype)
        logits = model(t_x)
        return int(torch.argmax(logits, dim=-1).item())

    steps_map = {
        "A": "CP removal + RMS norm + CNN forward + argmax",
        "B": "CP removal + FFT + RMS norm + CNN forward + argmax",
        "C": "CP removal + FFT + LS estimation + regularized ZF + RMS norm + CNN forward + argmax",
    }

    try:
        model.to(dev)
        model.eval()
        with torch.inference_mode():
            for _ in range(num_warmup):
                _run_once()
            if is_cuda:
                torch.cuda.synchronize(dev)

            pipe_ms: List[float] = []
            for _ in range(num_runs):
                if is_cuda:
                    torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                _run_once()
                if is_cuda:
                    torch.cuda.synchronize(dev)
                pipe_ms.append((time.perf_counter() - t0) * 1000.0)

        arr = np.asarray(pipe_ms, dtype=float)
        pipe_mean = float(np.mean(arr))
        cnn_mean = float(cnn_stats["latency_mean_ms"])
        return {
            "branch": branch,
            "device": str(dev),
            "window_length": L,
            "num_params": int(cnn_stats["num_params"]),
            "num_runs": num_runs,
            "steps_included": steps_map[branch],
            "cnn_forward": {
                "mean_ms": cnn_mean,
                "std_ms": float(cnn_stats["latency_std_ms"]),
                "p50_ms": float(cnn_stats["latency_p50_ms"]),
                "p95_ms": float(cnn_stats["latency_p95_ms"]),
                "p99_ms": float(cnn_stats["latency_p99_ms"]),
            },
            "branch_pipeline": {
                "mean_ms": pipe_mean,
                "std_ms": float(np.std(arr)),
                "p50_ms": float(np.percentile(arr, 50)),
                "p95_ms": float(np.percentile(arr, 95)),
                "p99_ms": float(np.percentile(arr, 99)),
            },
            "dsp_overhead_mean_ms": max(0.0, pipe_mean - cnn_mean),
        }
    finally:
        model.to(original_device)
        model.train(was_training)
