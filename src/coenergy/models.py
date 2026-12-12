"""PyTorch models mapping ``(T_int(t), U(t))`` to the six thermal indicators.

All models share the same interface: ``forward(temperature, excitation)`` takes two
``(B, T)`` tensors in physical units and returns a :class:`Prediction` holding the
indicators in physical units (W/K and hours) and, optionally, a log-variance per
indicator expressing the model's own uncertainty.

The output order is always ``[HLC, HLC_mit, HLC_ext, tau_b, tau_n, tau_inf]``, as
in :attr:`coenergy.data.ThermalDataset.indicators`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from coenergy.config import TIME_STEP_MINUTES

#: Number of predicted indicators.
N_INDICATORS = 6

#: Indicator families, as column indices of the indicator vector.
FAMILIES: dict[str, tuple[int, ...]] = {"HLC": (0,), "Hb": (1, 2), "CDT": (3, 4, 5)}


@dataclass
class Prediction:
    """Model output.

    Attributes:
        indicators: ``(B, 6)`` indicators in physical units.
        log_var: ``(B, 6)`` predicted variance of ``log(indicator)``, or ``None``
            for models without uncertainty.
    """

    indicators: torch.Tensor
    log_var: torch.Tensor | None = None


@dataclass(frozen=True)
class TargetStats:
    """Mean of each indicator, used to initialise output layers near the data."""

    mean: torch.Tensor  # (6,) physical units

    @classmethod
    def from_indicators(cls, indicators: torch.Tensor) -> TargetStats:
        """Compute the statistics on a training set of indicators."""
        return cls(mean=indicators.double().mean(dim=0).float())


class InputEncoder(nn.Module):
    """Turn raw ``T_int`` and ``U`` into normalised channels.

    Channels: ``(T - T0) / 5``, ``U / 8 kW`` and ``dT/dt`` in K/h divided by 5.
    Normalisation constants are fixed physical scales (not learnt from data), so
    the model behaves the same whatever subset it was trained on.
    """

    n_channels = 3

    def __init__(self, t0: float = 4.3, t_scale: float = 5.0, u_scale: float = 8000.0) -> None:
        super().__init__()
        self.t0, self.t_scale, self.u_scale = t0, t_scale, u_scale
        self.dt_hours = TIME_STEP_MINUTES / 60

    def forward(self, temperature: torch.Tensor, excitation: torch.Tensor) -> torch.Tensor:
        """Return a ``(B, 3, T)`` tensor."""
        t = (temperature - self.t0) / self.t_scale
        u = excitation / self.u_scale
        dtdt = torch.diff(temperature, dim=-1, prepend=temperature[:, :1]) / self.dt_hours
        return torch.stack([t, u, dtdt / self.t_scale], dim=1)


class PhysicalHead(nn.Module):
    """Map a feature vector to indicators that satisfy the physics by construction.

    * ``HLC_mit`` and ``HLC_ext`` are positive (exponential of a raw output) and
      ``HLC`` is their sum, so ``HLC = sum(Hb)`` holds exactly.
    * ``tau_n`` is positive, ``tau_inf = tau_n + d1`` and ``tau_b = tau_inf + d2``
      with ``d1, d2 > 0``, so ``tau_n < tau_inf < tau_b`` always holds.
    * Optionally a log-variance per indicator (heteroscedastic uncertainty).
    """

    def __init__(self, in_features: int, stats: TargetStats, with_uncertainty: bool = True) -> None:
        super().__init__()
        self.raw = nn.Linear(in_features, 5)
        self.log_var = nn.Linear(in_features, N_INDICATORS) if with_uncertainty else None
        mean = stats.mean
        # Start from the average building: raw outputs are log-quantities.
        init = torch.stack(
            [
                mean[1].log(),  # HLC_mit
                mean[2].log(),  # HLC_ext
                mean[4].log(),  # tau_n
                (mean[5] - mean[4]).clamp_min(1e-3).log(),  # tau_inf - tau_n
                (mean[3] - mean[5]).clamp_min(1e-3).log(),  # tau_b - tau_inf
            ]
        )
        with torch.no_grad():
            self.raw.weight.mul_(0.1)
            self.raw.bias.copy_(init)
            if self.log_var is not None:
                self.log_var.weight.mul_(0.1)
                self.log_var.bias.fill_(-2.0)

    def forward(self, features: torch.Tensor) -> Prediction:
        """Return indicators ordered ``[HLC, HLC_mit, HLC_ext, tau_b, tau_n, tau_inf]``."""
        raw = self.raw(features).clamp(-20, 20)
        hb = raw[:, 0:2].exp()
        tau_n = raw[:, 2].exp()
        tau_inf = tau_n + raw[:, 3].exp()
        tau_b = tau_inf + raw[:, 4].exp()
        hlc = hb.sum(dim=1)
        indicators = torch.stack([hlc, hb[:, 0], hb[:, 1], tau_b, tau_n, tau_inf], dim=1)
        log_var = None if self.log_var is None else self.log_var(features).clamp(-12, 6)
        return Prediction(indicators, log_var)


class ResidualBlock(nn.Module):
    """Two dilated convolutions with a residual connection (TCN block)."""

    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)
        self.norm1 = nn.BatchNorm1d(channels)
        self.norm2 = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the block to a ``(B, C, T)`` tensor."""
        y = F.gelu(self.norm1(self.conv1(x)))
        y = self.dropout(y)
        y = self.norm2(self.conv2(y))
        return F.gelu(x + y)


class TCNRegressor(nn.Module):
    """Temporal convolutional network with a physics-constrained head (option B).

    A strided stem halves the sequence (240 -> 120 points, 4 min resolution), then
    residual blocks with dilations ``1, 2, 4, ...`` give a receptive field covering
    the whole 8 h window. Global average and max pooling summarise the sequence,
    and :class:`PhysicalHead` produces the indicators.

    Args:
        stats: Training-set statistics used to initialise the head.
        channels: Width of the convolutional layers.
        n_blocks: Number of residual blocks (dilation doubles at each block).
        kernel_size: Convolution kernel size.
        dropout: Dropout rate inside the blocks.
        with_uncertainty: Predict a log-variance per indicator.
    """

    def __init__(
        self,
        stats: TargetStats,
        channels: int = 64,
        n_blocks: int = 6,
        kernel_size: int = 5,
        dropout: float = 0.0,
        with_uncertainty: bool = True,
    ) -> None:
        super().__init__()
        self.inputs = InputEncoder()
        self.stem = nn.Sequential(
            nn.Conv1d(InputEncoder.n_channels, channels, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(channels),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            *[ResidualBlock(channels, kernel_size, 2**i, dropout) for i in range(n_blocks)]
        )
        self.mlp = nn.Sequential(nn.Linear(2 * channels, 128), nn.GELU())
        self.head = PhysicalHead(128, stats, with_uncertainty)

    def forward(self, temperature: torch.Tensor, excitation: torch.Tensor) -> Prediction:
        """Predict the indicators of a batch of simulations."""
        x = self.blocks(self.stem(self.inputs(temperature, excitation)))
        pooled = torch.cat([x.mean(dim=-1), x.amax(dim=-1)], dim=1)
        return self.head(self.mlp(pooled))


class MLPRegressor(nn.Module):
    """Dense network on the raw concatenated series (option A, used as a baseline)."""

    def __init__(
        self,
        stats: TargetStats,
        n_timesteps: int = 240,
        hidden: int = 256,
        with_uncertainty: bool = True,
    ) -> None:
        super().__init__()
        self.inputs = InputEncoder()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(InputEncoder.n_channels * n_timesteps, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.head = PhysicalHead(hidden, stats, with_uncertainty)

    def forward(self, temperature: torch.Tensor, excitation: torch.Tensor) -> Prediction:
        """Predict the indicators of a batch of simulations."""
        return self.head(self.net(self.inputs(temperature, excitation)))


class MeanBaseline(nn.Module):
    """Always predict the training-set mean: the score any model must beat."""

    def __init__(self, stats: TargetStats) -> None:
        super().__init__()
        self.register_buffer("mean", stats.mean.clone())

    def forward(self, temperature: torch.Tensor, excitation: torch.Tensor) -> Prediction:
        """Return the mean indicators for every simulation."""
        return Prediction(self.mean.expand(temperature.shape[0], -1).clone())


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
