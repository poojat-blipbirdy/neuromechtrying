from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

LEGACY_SENSORY_PROTOCOL = "legacy"
VISION_CONTACT_PROTOCOL = "vision-contact-v1"
CONTACT_TERRAIN_PROTOCOL = "contact-terrain-v1"
CONTACT_TERRAIN_SENSORY_PROTOCOL = "contact-terrain-sensory-v2"
SENSORY_PROTOCOLS = (
    LEGACY_SENSORY_PROTOCOL,
    VISION_CONTACT_PROTOCOL,
    CONTACT_TERRAIN_PROTOCOL,
    CONTACT_TERRAIN_SENSORY_PROTOCOL,
)
LEGACY_CPG_TIMING = "controller-step"
REFERENCE_CPG_TIMING = "reference-60hz"
CPG_TIMING_PROTOCOLS = (LEGACY_CPG_TIMING, REFERENCE_CPG_TIMING)


@dataclass(frozen=True)
class Observation:
    joint_position: np.ndarray
    joint_velocity: np.ndarray
    roll_pitch: np.ndarray
    body_velocity: np.ndarray
    angular_velocity: np.ndarray
    foot_contact: np.ndarray
    foot_contact_force: np.ndarray
    terrain_ahead: float
    characteristic_length_m: float = 0.26
    body_mass_kg: float = 3.76
    leg_count: int = 6
    root_position: np.ndarray | None = None
    root_rotation: np.ndarray | None = None
    foot_position: np.ndarray | None = None
    terrain_height_at: Callable[[np.ndarray], float] | None = None

    def vector(self) -> np.ndarray:
        if self.leg_count <= 0:
            raise ValueError("leg_count must be positive")
        gravity = 9.81
        time_scale = np.sqrt(self.characteristic_length_m / gravity)
        velocity_scale = np.sqrt(gravity * self.characteristic_length_m)
        support_force_scale = self.body_mass_kg * gravity / self.leg_count
        return np.concatenate(
            (
                self.joint_position.reshape(-1) / np.pi,
                self.joint_velocity.reshape(-1) * time_scale,
                self.roll_pitch / np.pi,
                self.body_velocity / velocity_scale,
                self.angular_velocity * time_scale,
                self.foot_contact.astype(float),
                self.foot_contact_force / support_force_scale,
                np.array([self.terrain_ahead]),
            )
        )


class CPG_RBFN:
    """Discrete SO(2)-CPG and Gaussian RBFN, using a supplied 20-kernel policy.

    The oscillator and basis mapping follow the reference implementation's
    ordering. The loaded policy weights are fixed; no reinforcement learning
    or online weight adaptation is performed here.
    """

    centers_1 = np.array(
        [
            -0.19629085003193042, -0.1803803684879207,
            -0.15030423182556196, -0.1082190635329925,
            -0.05613592095571705, 0.003603295724092634,
            0.06687723768723556, 0.12579827631841214,
            0.17021873540086016, 0.1937555738192009,
            0.1958824414584636, 0.1798116888694056,
            0.14960025950775502, 0.10739906577384264,
            0.05522169395134108, -0.004574948781670868,
            -0.06782267707017003, -0.12657531224953125,
            -0.17069688838001223, -0.19390211387205736,
        ],
        dtype=float,
    )
    centers_2 = np.array(
        [
            0.006249717362699904, 0.06958848153189617,
            0.1281375358718078, 0.1717668091697633,
            0.19437367595071275, 0.1964003046602903,
            0.18120355848904637, 0.15172887207945684,
            0.11015129843719734, 0.0584812790943683,
            -0.0072166917838656, -0.0704724839678656,
            -0.12881358922556163, -0.17213263267403218,
            -0.19442094097003218, -0.19618250847744553,
            -0.18077260364239828, -0.15111838485887752,
            -0.10938829351684973, -0.057593993857780745,
        ],
        dtype=float,
    )

    def __init__(
        self,
        policy_path: str | Path,
        *,
        phi: float = 0.015 * np.pi,
        alpha: float = 1.01,
        kernel_beta: float = 0.04,
    ) -> None:
        if phi <= 0 or kernel_beta <= 0:
            raise ValueError("phi and kernel_beta must be positive")
        with Path(policy_path).open(encoding="utf-8") as policy_file:
            policy = json.load(policy_file)
        if policy.get("checked", "indirect") != "indirect":
            raise ValueError("the reference controller requires indirect encoding")
        parameter_values = policy.get("parameters", policy.get("ParameterSet"))
        weights = np.asarray(parameter_values, dtype=float)
        if weights.shape != (60,):
            raise ValueError(f"expected 60 policy weights, got {weights.shape}")

        self.weights = weights.reshape(3, 20)
        self.phi = float(phi)
        self.alpha = float(alpha)
        self.kernel_beta = float(kernel_beta)
        self.period_samples = max(2, round(2.0 * np.pi / self.phi))
        self.half_period = self.period_samples // 2
        self.oscillator = np.array([0.2012, 0.0], dtype=float)
        self.history = np.zeros((300, 2), dtype=float)
        self.history_index = 0
        self.last_target = np.zeros((6, 3), dtype=float)
        self.sensory_protocol = LEGACY_SENSORY_PROTOCOL
        self.timing_protocol = LEGACY_CPG_TIMING
        self.reference_period_s = 1.0 / 60.0
        self._timing_elapsed_s = self.reference_period_s

    def get_trainable_parameters(self) -> np.ndarray:
        return self.weights.reshape(-1).copy()

    def set_trainable_parameters(self, parameters: np.ndarray) -> None:
        values = np.asarray(parameters, dtype=float)
        if values.shape != (60,) or not np.all(np.isfinite(values)):
            raise ValueError("CPG-RBFN requires 60 finite weights")
        self.weights = values.reshape(3, 20).copy()

    def reset(self) -> None:
        self.oscillator[:] = (0.2012, 0.0)
        self.history.fill(0.0)
        self.history_index = 0
        self.last_target.fill(0.0)
        self._timing_elapsed_s = self.reference_period_s

    def step(self, observation: Observation, dt: float) -> np.ndarray:
        del observation
        if dt <= 0 or not np.isfinite(dt):
            raise ValueError("dt must be positive and finite")
        if self.timing_protocol not in CPG_TIMING_PROTOCOLS:
            raise ValueError(f"unsupported CPG timing protocol: {self.timing_protocol}")
        if self.timing_protocol == REFERENCE_CPG_TIMING:
            self._timing_elapsed_s += dt
            updates = int((self._timing_elapsed_s + 1e-12) / self.reference_period_s)
            self._timing_elapsed_s -= updates * self.reference_period_s
            for _ in range(updates):
                self._step_reference()
            return self.last_target.copy()
        return self._step_reference()

    def _step_reference(self) -> np.ndarray:
        angle = self.phi
        cosine, sine = np.cos(angle), np.sin(angle)
        rotation = self.alpha * np.array(
            [[cosine, sine], [-sine, cosine]], dtype=float
        )
        self.oscillator = np.tanh(rotation @ self.oscillator)

        self.history[self.history_index] = self.oscillator
        current = self.history[self.history_index]
        delayed = self.history[(self.history_index - self.half_period) % len(self.history)]
        current_kernels = np.exp(
            -(
                (current[0] - self.centers_1) ** 2
                + (current[1] - self.centers_2) ** 2
            )
            / self.kernel_beta
        )
        delayed_kernels = np.exp(
            -(
                (delayed[0] - self.centers_1) ** 2
                + (delayed[1] - self.centers_2) ** 2
            )
            / self.kernel_beta
        )

        targets = np.empty((6, 3), dtype=float)
        for joint in range(3):
            targets[:, joint:joint + 1] = (
                self.weights[joint] @ current_kernels
            )
            targets[1::2, joint] = self.weights[joint] @ delayed_kernels

        self.history_index = (self.history_index + 1) % len(self.history)
        self.last_target = targets
        return targets.copy()


class _CTRNNBase:
    def __init__(self, *, time_constant: float = 0.4) -> None:
        if time_constant <= 0:
            raise ValueError("time_constant must be positive")
        self.time_constant = float(time_constant)
        self.state = np.array([0.22, -0.11, -0.11, -0.22, 0.11, 0.11])
        self.last_target = np.zeros((6, 3), dtype=float)
        self.sensory_protocol = LEGACY_SENSORY_PROTOCOL
        self.readout_bias = np.array([0.0, 1.65, -0.45], dtype=float)
        self.readout_gain = np.array([0.35, 0.25, -0.25], dtype=float)
        self.sensory_weights = np.zeros((6, 57), dtype=float)
        for leg in range(6):
            self.sensory_weights[leg, 3 * leg] = -0.08
            self.sensory_weights[leg, 44 + leg] = 0.28
            self.sensory_weights[leg, 50 + leg] = 0.81
            self.sensory_weights[leg, 36] = -0.05 if leg < 3 else 0.05
            self.sensory_weights[leg, 37] = 0.05 if leg % 2 == 0 else -0.05
            self.sensory_weights[leg, 56] = 0.35

    def get_trainable_parameters(self) -> np.ndarray:
        return np.concatenate(
            (
                self.recurrent.reshape(-1),
                self.readout_gain,
                self.readout_bias,
                np.array([np.log(self.time_constant)]),
            )
        )

    def set_trainable_parameters(self, parameters: np.ndarray) -> None:
        values = np.asarray(parameters, dtype=float)
        expected = 43
        if values.shape != (expected,) or not np.all(np.isfinite(values)):
            raise ValueError(f"{type(self).__name__} requires {expected} finite parameters")
        self.recurrent = values[:36].reshape(6, 6).copy()
        self.readout_gain = values[36:39].copy()
        self.readout_bias = values[39:42].copy()
        self.time_constant = float(np.exp(np.clip(values[42], -5.0, 2.0)))

    def reset(self) -> None:
        self.state[:] = (0.22, -0.11, -0.11, -0.22, 0.11, 0.11)
        self.last_target.fill(0.0)

    def _readout(self) -> np.ndarray:
        signal = np.tanh(self.state)
        targets = self.readout_bias + signal[:, None] * self.readout_gain
        targets = targets.copy()
        self.last_target = targets
        return targets.copy()


class CTRNN(_CTRNNBase):
    """Six-state autonomous CTRNN without a separately represented CPG."""

    def __init__(self, *, time_constant: float = 0.4, gain: float = 2.5) -> None:
        super().__init__(time_constant=time_constant)
        self.gain = float(gain)
        self.recurrent = np.zeros((6, 6), dtype=float)
        for group in range(2):
            base = 3 * group
            self.recurrent[base, base + 2] = -self.gain
            self.recurrent[base + 1, base] = -self.gain
            self.recurrent[base + 2, base + 1] = -self.gain

    def step(self, observation: Observation, dt: float) -> np.ndarray:
        if dt <= 0:
            raise ValueError("dt must be positive")
        sensory_drive = self.sensory_weights @ observation.vector()
        activity = self.recurrent @ self.state + sensory_drive
        derivative = (-self.state + np.tanh(activity)) / self.time_constant
        self.state += dt * derivative
        return self._readout()


class CoupledCTRNN(_CTRNNBase):
    """CTRNN with an explicitly represented oscillator coupled into its state."""

    tripod_phase = np.array([0.0, np.pi, np.pi, 0.0, 0.0, np.pi])

    def __init__(
        self,
        *,
        time_constant: float = 0.4,
        oscillator_frequency_hz: float = 0.2,
        coupling: float = 1.5,
        sensory_gain: float = 0.03,
    ) -> None:
        super().__init__(time_constant=time_constant)
        if oscillator_frequency_hz <= 0:
            raise ValueError("oscillator_frequency_hz must be positive")
        self.phase = 0.0
        self.frequency = 2.0 * np.pi * oscillator_frequency_hz
        self.coupling = float(coupling)
        self.sensory_gain = float(sensory_gain)
        self.recurrent = np.zeros((6, 6), dtype=float)
        for leg in range(6):
            self.recurrent[leg, (leg - 1) % 6] = 0.15
            self.recurrent[leg, (leg + 1) % 6] = 0.15

    def reset(self) -> None:
        super().reset()
        self.phase = 0.0

    def get_trainable_parameters(self) -> np.ndarray:
        return np.concatenate(
            (
                super().get_trainable_parameters(),
                np.array(
                    [self.coupling, np.log(self.frequency), self.sensory_gain]
                ),
            )
        )

    def set_trainable_parameters(self, parameters: np.ndarray) -> None:
        values = np.asarray(parameters, dtype=float)
        if values.shape != (46,) or not np.all(np.isfinite(values)):
            raise ValueError("CoupledCTRNN requires 46 finite parameters")
        super().set_trainable_parameters(values[:43])
        self.coupling = float(values[43])
        self.frequency = float(np.exp(np.clip(values[44], -3.0, 2.0)))
        self.sensory_gain = float(values[45])
        if self.frequency <= 0:
            raise ValueError("oscillator frequency must be positive")

    def step(self, observation: Observation, dt: float) -> np.ndarray:
        if dt <= 0:
            raise ValueError("dt must be positive")
        self.phase = (self.phase + self.frequency * dt) % (2.0 * np.pi)
        sensory_drive = (
            self.sensory_gain
            * self.sensory_weights
            @ observation.vector()
        )
        phase_drive = np.sin(self.phase + self.tripod_phase)
        activity = (
            self.recurrent @ self.state
            + self.coupling * phase_drive
            + sensory_drive
        )
        derivative = (-self.state + np.tanh(activity)) / self.time_constant
        self.state += dt * derivative
        return self._readout()
