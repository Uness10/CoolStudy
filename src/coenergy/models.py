"""PyTorch models mapping ``(T_int(t), U(t))`` to the six thermal indicators.

All models share the same interface: ``forward(temperature, excitation)`` takes two
``(B, T)`` tensors in physical units and returns a :class:`Prediction` holding the
indicators in physical units (W/K and hours) and, optionally, a log-variance per
indicator expressing the model's own uncertainty.

The output order is always ``[HLC, HLC_mit, HLC_ext, tau_b, tau_n, tau_inf]``, as
in :attr:`coenergy.data.ThermalDataset.indicators`.

Design: a shared encoder reads the time series, then one small head per indicator
family turns the shared features into that family's indicators. The ``Hb`` head
predicts ``HLC_mit`` and ``HLC_ext``; ``HLC`` is never predicted directly but
computed as their sum, so the constraint ``HLC = HLC_mit + HLC_ext`` holds exactly.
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
        return cls(mean=indicators.double().mean(dim=0).float().cpu())


class InputEncoder(nn.Module):
    """Turn raw ``T_int`` and ``U`` into normalised channels.

    Channels:

    1. ``(T - T0) / 5``: indoor temperature, relative to the common initial state.
    2. ``U / 8 kW``: injected power.
    3. ``dT/dt / 5``: temperature slope in K/h (reveals the fast air dynamics).
    4. ``t / 8 h``: elapsed time. Convolutions and pooling are blind to absolute
       time, yet the response to a switch depends on how charged the walls already are.
    5. ``E(t) / 64 kWh``: cumulative injected energy. ``T`` against ``E`` is the
       building's apparent heat capacity, a direct handle on the inertia.

    Normalisation constants are fixed physical scales (not learnt from data), so
    the model behaves the same whatever subset it was trained on.
    """

    n_channels = 5

    def __init__(self, t0: float = 4.3, t_scale: float = 5.0, u_scale: float = 8000.0) -> None:
        super().__init__()
        self.t0, self.t_scale, self.u_scale = t0, t_scale, u_scale
        self.dt_hours = TIME_STEP_MINUTES / 60

    def forward(self, temperature: torch.Tensor, excitation: torch.Tensor) -> torch.Tensor:
        """Return a ``(B, 5, T)`` tensor."""
        n_steps = temperature.shape[-1]
        duration = n_steps * self.dt_hours
        t = (temperature - self.t0) / self.t_scale
        u = excitation / self.u_scale
        dtdt = torch.diff(temperature, dim=-1, prepend=temperature[:, :1]) / self.dt_hours
        time = torch.arange(n_steps, device=temperature.device, dtype=temperature.dtype)
        time = (time * self.dt_hours / duration).expand_as(temperature)
        energy = torch.cumsum(u, dim=-1) * self.dt_hours / duration
        return torch.stack([t, u, dtdt / self.t_scale, time, energy], dim=1)


def _mlp(in_features: int, hidden: int, out_features: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_features, hidden), nn.GELU(), nn.Linear(hidden, out_features))


class FamilyHeads(nn.Module):
    """One head per indicator family, physics satisfied by construction.

    * ``Hb`` head: ``HLC_mit`` and ``HLC_ext`` are positive (exponential of a raw
      output) and ``HLC`` is their sum, so ``HLC = sum(Hb)`` holds exactly. Since
      ``HLC`` has no parameters of its own, the ``HLC`` family loss trains the
      ``Hb`` head too: the sum is learnt jointly with its parts.
    * ``CDT`` head: ``tau_n`` is positive, ``tau_inf = tau_n + d1`` and
      ``tau_b = tau_inf + d2`` with ``d1, d2 > 0``, so ``tau_n < tau_inf < tau_b``.
    * Each head also predicts a log-variance per indicator of its family
      (heteroscedastic uncertainty), when ``with_uncertainty`` is set.

    The heads run in float32 even under mixed precision: exponentials and
    logarithms of physical quantities do not fit comfortably in float16.
    """

    def __init__(
        self,
        in_features: int,
        stats: TargetStats,
        hidden: int = 64,
        with_uncertainty: bool = True,
    ) -> None:
        super().__init__()
        self.with_uncertainty = with_uncertainty
        # Hb head: HLC_mit, HLC_ext (+ log-variances of HLC, HLC_mit, HLC_ext).
        self.hb = _mlp(in_features, hidden, 5 if with_uncertainty else 2)
        # CDT head: three raw log-quantities (+ log-variances of tau_b, tau_n, tau_inf).
        self.cdt = _mlp(in_features, hidden, 6 if with_uncertainty else 3)
        mean = stats.mean.float()
        hb_init = torch.stack([mean[1].log(), mean[2].log()])
        cdt_init = torch.stack(
            [
                mean[4].log(),  # tau_n
                (mean[5] - mean[4]).clamp_min(1e-3).log(),  # tau_inf - tau_n
                (mean[3] - mean[5]).clamp_min(1e-3).log(),  # tau_b - tau_inf
            ]
        )
        # Start from the average building: raw outputs are log-quantities.
        with torch.no_grad():
            for head, init in ((self.hb, hb_init), (self.cdt, cdt_init)):
                last = head[-1]
                last.weight.mul_(0.1)
                last.bias.zero_()
                last.bias[: len(init)].copy_(init)
                if with_uncertainty:
                    last.bias[len(init) :].fill_(-2.0)

    def forward(self, features: torch.Tensor) -> Prediction:
        """Return indicators ordered ``[HLC, HLC_mit, HLC_ext, tau_b, tau_n, tau_inf]``."""
        with torch.autocast(device_type=features.device.type, enabled=False):
            features = features.float()
            hb_out = self.hb(features)
            cdt_out = self.cdt(features)
            hb = hb_out[:, :2].clamp(-20, 20).exp()
            raw_tau = cdt_out[:, :3].clamp(-20, 20)
            tau_n = raw_tau[:, 0].exp()
            tau_inf = tau_n + raw_tau[:, 1].exp()
            tau_b = tau_inf + raw_tau[:, 2].exp()
            hlc = hb.sum(dim=1)
            indicators = torch.stack([hlc, hb[:, 0], hb[:, 1], tau_b, tau_n, tau_inf], dim=1)
            log_var = None
            if self.with_uncertainty:
                # Columns: HLC, HLC_mit, HLC_ext | tau_b, tau_n, tau_inf.
                log_var = torch.cat([hb_out[:, 2:5], cdt_out[:, 3:6]], dim=1).clamp(-12, 6)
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
    """Temporal convolutional network with per-family physical heads (option B).

    A strided stem halves the sequence (240 -> 120 points, 4 min resolution), then
    residual blocks with dilations ``1, 2, 4, ...`` give a receptive field covering
    the whole 8 h window. Global average and max pooling, plus the last time step
    (the state reached at the end of the test), summarise the sequence, and
    :class:`FamilyHeads` produces the indicators.

    Args:
        stats: Training-set statistics used to initialise the heads.
        channels: Width of the convolutional layers.
        n_blocks: Number of residual blocks (dilation doubles at each block).
        kernel_size: Convolution kernel size.
        dropout: Dropout rate inside the blocks.
        hidden: Width of the shared dense layer (each family head uses half of it).
        with_uncertainty: Predict a log-variance per indicator.
    """

    def __init__(
        self,
        stats: TargetStats,
        channels: int = 64,
        n_blocks: int = 6,
        kernel_size: int = 5,
        dropout: float = 0.0,
        hidden: int = 128,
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
        self.shared = nn.Sequential(nn.Linear(3 * channels, hidden), nn.GELU())
        self.heads = FamilyHeads(hidden, stats, hidden // 2, with_uncertainty)

    def forward(self, temperature: torch.Tensor, excitation: torch.Tensor) -> Prediction:
        """Predict the indicators of a batch of simulations."""
        x = self.blocks(self.stem(self.inputs(temperature, excitation)))
        pooled = torch.cat([x.mean(dim=-1), x.amax(dim=-1), x[..., -1]], dim=1)
        return self.heads(self.shared(pooled))


class CNNGRURegressor(nn.Module):
    """Hybrid CNN-GRU, the architecture of Nassif et al. (coEnergy preprint, section 2.1.2).

    Convolutions extract local patterns (switches, slopes) and halve the
    resolution; a GRU then reads the sequence step by step, carrying a state much
    like the thermal state of the walls. The last hidden state and the mean of the
    GRU outputs summarise the test, and :class:`FamilyHeads` produces the
    indicators, with the same physical constraints as the TCN.

    The GRU runs in float32 even under mixed precision (recurrent kernels are less
    tolerant of bfloat16 than convolutions).

    Args:
        stats: Training-set statistics used to initialise the heads.
        channels: Width of the convolutional layers.
        n_conv: Number of convolution layers after the strided stem.
        kernel_size: Convolution kernel size.
        gru_hidden: Size of the GRU state.
        gru_layers: Number of stacked GRU layers.
        hidden: Width of the shared dense layer (each family head uses half of it).
        with_uncertainty: Predict a log-variance per indicator.
    """

    def __init__(
        self,
        stats: TargetStats,
        channels: int = 64,
        n_conv: int = 2,
        kernel_size: int = 5,
        gru_hidden: int = 128,
        gru_layers: int = 2,
        hidden: int = 128,
        with_uncertainty: bool = True,
    ) -> None:
        super().__init__()
        self.inputs = InputEncoder()
        layers: list[nn.Module] = [
            nn.Conv1d(InputEncoder.n_channels, channels, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(channels),
            nn.GELU(),
        ]
        for _ in range(n_conv):
            layers += [
                nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(channels),
                nn.GELU(),
            ]
        self.conv = nn.Sequential(*layers)
        self.gru = nn.GRU(channels, gru_hidden, num_layers=gru_layers, batch_first=True)
        self.shared = nn.Sequential(nn.Linear(2 * gru_hidden, hidden), nn.GELU())
        self.heads = FamilyHeads(hidden, stats, hidden // 2, with_uncertainty)

    def forward(self, temperature: torch.Tensor, excitation: torch.Tensor) -> Prediction:
        """Predict the indicators of a batch of simulations."""
        x = self.conv(self.inputs(temperature, excitation)).transpose(1, 2)  # (B, T', C)
        with torch.autocast(device_type=x.device.type, enabled=False):
            out, h = self.gru(x.float())
        features = torch.cat([h[-1], out.mean(dim=1)], dim=1)
        return self.heads(self.shared(features))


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
        self.heads = FamilyHeads(hidden, stats, hidden // 2, with_uncertainty)

    def forward(self, temperature: torch.Tensor, excitation: torch.Tensor) -> Prediction:
        """Predict the indicators of a batch of simulations."""
        return self.heads(self.net(self.inputs(temperature, excitation)))


class MeanBaseline(nn.Module):
    """Always predict the training-set mean: the score any model must beat."""

    def __init__(self, stats: TargetStats) -> None:
        super().__init__()
        self.register_buffer("mean", stats.mean.clone())

    def forward(self, temperature: torch.Tensor, excitation: torch.Tensor) -> Prediction:
        """Return the mean indicators for every simulation."""
        return Prediction(self.mean.expand(temperature.shape[0], -1).clone())


#: Models that :func:`build_model` and the checkpoints know by name.
MODEL_CLASSES: dict[str, type[nn.Module]] = {
    "TCNRegressor": TCNRegressor,
    "CNNGRURegressor": CNNGRURegressor,
    "MLPRegressor": MLPRegressor,
}

#: Models that read series of any length (usable on truncated tests).
ANY_LENGTH_MODELS: frozenset[str] = frozenset({"TCNRegressor", "CNNGRURegressor"})


def build_model(name: str, stats: TargetStats, **kwargs: object) -> nn.Module:
    """Instantiate a model by class name (a key of :data:`MODEL_CLASSES`)."""
    return MODEL_CLASSES[name](stats=stats, **kwargs)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
