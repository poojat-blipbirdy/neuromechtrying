from __future__ import annotations

import numpy as np

from .controllers import (
    CONTACT_TERRAIN_SENSORY_PROTOCOL,
    CONTACT_TERRAIN_PROTOCOL,
    CPG_RBFN,
    CTRNN,
    CoupledCTRNN,
    Observation,
    REFERENCE_CPG_TIMING,
)


class _HexapodFootTargets:
    def _init_foot_targets(self, lock_stance_feet: bool) -> None:
        self.lock_stance_feet = lock_stance_feet
        self.stance_anchor_world = np.zeros((6, 2), dtype=float)
        self.stance_anchor_valid = np.zeros(6, dtype=bool)
        self.bump = np.zeros(6)
        self.hips = np.array(
            [(0.14, 0.085), (0.0, 0.105), (-0.14, 0.085),
             (0.14, -0.085), (0.0, -0.105), (-0.14, -0.085)]
        )
        self.yaws = np.arctan2(self.hips[:, 1], self.hips[:, 0])

    def _reset_foot_targets(self) -> None:
        self.bump.fill(0.0)
        self.stance_anchor_world.fill(0.0)
        self.stance_anchor_valid.fill(False)

    def _foot_targets(
        self, observation: Observation, dt: float,
        stride: np.ndarray, lifts: np.ndarray, stance: np.ndarray,
    ) -> np.ndarray:
        if observation.root_position is None or observation.root_rotation is None or observation.terrain_height_at is None:
            raise ValueError("hexapod walking requires pose and terrain height")
        terrain_height = observation.terrain_height_at
        root_position = observation.root_position[:2]
        root_rotation = observation.root_rotation[:2, :2]
        nominal_feet = self.hips + 0.10 * np.column_stack(
            (np.cos(self.yaws), np.sin(self.yaws))
        )
        nominal_world = root_position + nominal_feet @ root_rotation.T
        center_ground = float(np.median([terrain_height(point) for point in nominal_world]))
        target = np.empty((6, 3))
        for leg, yaw in enumerate(self.yaws):
            dx = stride[leg]
            lift = max(0.0, float(lifts[leg]))
            in_stance = stance[leg]
            if lift > 0.01 and observation.foot_contact[leg] and not in_stance:
                self.bump[leg] = min(0.02, self.bump[leg] + 0.1 * dt)
            elif lift < 0.003:
                self.bump[leg] = 0.0
            if self.lock_stance_feet:
                if in_stance and observation.foot_contact[leg]:
                    if not self.stance_anchor_valid[leg]:
                        if (
                            observation.foot_position is None
                            or observation.foot_position.shape != (6, 3)
                        ):
                            raise ValueError(
                                "stance-foot locking requires six measured foot positions"
                            )
                        self.stance_anchor_world[leg] = observation.foot_position[leg, :2]
                        self.stance_anchor_valid[leg] = True
                else:
                    self.stance_anchor_valid[leg] = False
            anchored = self.lock_stance_feet and self.stance_anchor_valid[leg]
            if in_stance:
                lift = 0.0
            lift += self.bump[leg]
            local_x = 0.10 + dx * np.cos(yaw)
            local_y = -dx * np.sin(yaw)
            if anchored:
                foot_world = self.stance_anchor_world[leg].copy()
                foot_local = root_rotation.T @ (foot_world - root_position)
                relative = foot_local - self.hips[leg]
                local_x = relative[0] * np.cos(yaw) + relative[1] * np.sin(yaw)
                local_y = -relative[0] * np.sin(yaw) + relative[1] * np.cos(yaw)
            else:
                foot_local = self.hips[leg] + np.array(
                    [0.10 * np.cos(yaw) + dx, 0.10 * np.sin(yaw)]
                )
                foot_world = root_position + root_rotation @ foot_local
            bc = np.arctan2(local_y, local_x)
            radial = np.hypot(local_x, local_y) - 0.06
            ground = terrain_height(foot_world)
            ahead = foot_world + root_rotation @ np.array([0.06, 0.0])
            obstacle = max(0.0, terrain_height(ahead) - ground)
            lift += obstacle * min(1.0, lift / 0.025)
            height = ground - center_ground
            down = 0.18 - 0.024 - height - lift
            if anchored:
                maximum_distance = 0.20 * np.cos(0.125)
                radial = min(
                    radial,
                    np.sqrt(max(0.0, maximum_distance**2 - down**2)),
                )
            else:
                margin = 0.25
                radial = min(
                    radial,
                    np.sqrt(max(0.0, 0.09**2 - (down - 0.11 * np.cos(margin))**2))
                    - 0.11 * np.sin(margin),
                )
            knee_cos = np.clip(
                (radial**2 + down**2 - 0.09**2 - 0.11**2) / (2.0 * 0.09 * 0.11),
                -1.0, 1.0,
            )
            knee = np.arccos(knee_cos)
            hip = np.arctan2(down, radial) - np.arctan2(
                0.11 * np.sin(knee), 0.09 + 0.11 * np.cos(knee)
            )
            target[leg] = (bc * (-1.0 if leg >= 3 else 1.0), hip, knee)
        self.last_target = target
        return target.copy()


class HexapodWalkingCPG(_HexapodFootTargets, CPG_RBFN):
    """CPG-RBFN foot trajectory with terrain and contact feedback."""

    required_morphology_model = "morf-like-hexapod-outward-knee-v2"
    controller_version = "hexapod-tripod-walking-v2"

    def __init__(
        self,
        *,
        leg_phase_offsets: np.ndarray | None = None,
        stance_duty_cycle: float = 0.5,
        lock_stance_feet: bool = False,
    ) -> None:
        if not np.isfinite(stance_duty_cycle) or not 0.0 < stance_duty_cycle < 1.0:
            raise ValueError("stance_duty_cycle must be finite and between 0 and 1")
        self.phi = 2.0 * np.pi / 60.0
        self.alpha = 1.01
        self.kernel_beta = 0.01
        self.reference_period_s = 1.0 / 60.0
        self.timing_protocol = REFERENCE_CPG_TIMING
        self.sensory_protocol = CONTACT_TERRAIN_PROTOCOL
        self.uses_internal_sensory_feedback = True
        self.oscillator = np.array([0.2012, 0.0])
        self.last_target = np.zeros((6, 3))
        self._timing_elapsed_s = 0.0
        self.leg_phase_offsets = np.asarray(
            leg_phase_offsets if leg_phase_offsets is not None
            else (0.0, np.pi, 0.0, np.pi, 0.0, np.pi),
            dtype=float,
        )
        if self.leg_phase_offsets.shape != (6,) or not np.all(
            np.isfinite(self.leg_phase_offsets)
        ):
            raise ValueError("leg_phase_offsets must contain six finite values")
        self.stance_duty_cycle = float(stance_duty_cycle)
        self._init_foot_targets(lock_stance_feet)

        theta = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
        states = np.column_stack((0.196 * np.cos(theta), -0.196 * np.sin(theta)))
        kernels = self._kernels(states)
        phase = theta / (2.0 * np.pi)
        if self.stance_duty_cycle == 0.5:
            stride = 0.0207825 * (
                1.0 - 2.0 * np.minimum(theta, 2.0 * np.pi - theta) / np.pi
            )
            lift = 0.025 * np.maximum(0.0, -np.sin(theta))
        else:
            stance = phase < self.stance_duty_cycle
            swing = np.clip(
                (phase - self.stance_duty_cycle) / (1.0 - self.stance_duty_cycle),
                0.0,
                1.0,
            )
            swing_progress = np.clip((swing - 0.2) / 0.6, 0.0, 1.0)
            swing_progress = swing_progress**2 * (3.0 - 2.0 * swing_progress)
            stride = np.where(
                stance,
                0.0207825 * (1.0 - 2.0 * phase / self.stance_duty_cycle),
                0.0207825 * (-1.0 + 2.0 * swing_progress),
            )
            lift = np.where(stance, 0.0, 0.025 * np.sin(np.pi * swing))
        trajectory = np.column_stack((stride, lift))
        self.weights = np.linalg.lstsq(kernels, trajectory, rcond=1e-5)[0].T

    def _kernels(self, states: np.ndarray) -> np.ndarray:
        return np.exp(
            -((states[..., 0, None] - self.centers_1) ** 2
              + (states[..., 1, None] - self.centers_2) ** 2) / self.kernel_beta
        )

    def get_trainable_parameters(self) -> np.ndarray:
        return self.weights.reshape(-1).copy()

    def set_trainable_parameters(self, parameters: np.ndarray) -> None:
        values = np.asarray(parameters, dtype=float)
        if values.shape != (40,) or not np.all(np.isfinite(values)):
            raise ValueError("walking CPG-RBFN requires 40 finite weights")
        self.weights = values.reshape(2, 20).copy()

    def reset(self) -> None:
        self.oscillator[:] = (0.2012, 0.0)
        self.last_target.fill(0.0)
        self._reset_foot_targets()
        self._timing_elapsed_s = 0.0

    def step(self, observation: Observation, dt: float) -> np.ndarray:
        if dt <= 0 or not np.isfinite(dt):
            raise ValueError("dt must be positive and finite")
        if self.timing_protocol != REFERENCE_CPG_TIMING or self.sensory_protocol != CONTACT_TERRAIN_PROTOCOL:
            raise ValueError("hexapod walking requires reference timing and contact-terrain feedback")
        if observation.root_position is None or observation.root_rotation is None or observation.terrain_height_at is None:
            raise ValueError("hexapod walking requires pose and terrain height")

        self._timing_elapsed_s += dt
        updates = int((self._timing_elapsed_s + 1e-12) / self.reference_period_s)
        self._timing_elapsed_s -= updates * self.reference_period_s
        c, s = np.cos(self.phi), np.sin(self.phi)
        rotation = self.alpha * np.array([[c, s], [-s, c]])
        for _ in range(updates):
            self.oscillator = np.tanh(rotation @ self.oscillator)

        oscillator_phase = np.arctan2(-self.oscillator[1], self.oscillator[0])
        stride = np.empty(6)
        lifts = np.empty(6)
        stance = np.empty(6, dtype=bool)
        for leg in range(6):
            phase_offset = self.leg_phase_offsets[leg]
            phase_cos, phase_sin = np.cos(phase_offset), np.sin(phase_offset)
            state = np.array(
                [
                    phase_cos * self.oscillator[0] + phase_sin * self.oscillator[1],
                    -phase_sin * self.oscillator[0] + phase_cos * self.oscillator[1],
                ]
            )
            stride[leg], lifts[leg] = self.weights @ self._kernels(state)
            leg_phase = (oscillator_phase + phase_offset) % (2.0 * np.pi)
            stance[leg] = leg_phase < self.stance_duty_cycle * 2.0 * np.pi
        return self._foot_targets(observation, dt, stride, lifts, stance)


class HexapodWalkingCTRNN(_HexapodFootTargets, CTRNN):
    """Autonomous sensory CTRNN with an alternating-tripod foot readout."""

    required_morphology_model = "morf-like-hexapod-outward-knee-v2"
    controller_version = "hexapod-tripod-ctrnn-v1"
    gait_groups = ((0, 2, 4), (1, 3, 5))
    uses_internal_sensory_feedback = True
    tripod_sign = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])

    def __init__(self) -> None:
        super().__init__(time_constant=0.3)
        self._init_foot_targets(lock_stance_feet=False)
        self.sensory_protocol = CONTACT_TERRAIN_SENSORY_PROTOCOL
        self.sensory_weights *= 0.03
        self.readout_gain[:] = (0.0207825 / 0.42, 0.025 / 0.72, 0.0)
        self.readout_bias.fill(0.0)

    def reset(self) -> None:
        super().reset()
        self._reset_foot_targets()

    def _neural_differences(self, observation: Observation, dt: float) -> np.ndarray:
        if dt <= 0 or not np.isfinite(dt):
            raise ValueError("dt must be positive and finite")
        if self.sensory_protocol != CONTACT_TERRAIN_SENSORY_PROTOCOL:
            raise ValueError("walking CTRNN requires full contact-terrain feedback")
        activity = self.recurrent @ self.state + self.sensory_weights @ observation.vector()
        self.state += dt * (-self.state + np.tanh(activity)) / self.time_constant
        return (self.state[:3] - self.state[3:]) / 2.0

    def step(self, observation: Observation, dt: float) -> np.ndarray:
        difference = self._neural_differences(observation, dt)
        fore_aft = self.tripod_sign * difference[0]
        lift_drive = self.tripod_sign * (difference[1] - difference[2])
        stride = np.clip(
            self.readout_bias[0] + self.readout_gain[0] * fore_aft
            + self.readout_gain[2] * lift_drive, -0.04, 0.04,
        )
        lift = np.clip(
            self.readout_bias[1] + self.readout_gain[1] * lift_drive
            + self.readout_bias[2] * np.abs(fore_aft), 0.0, 0.05,
        )
        return self._foot_targets(observation, dt, stride, lift, lift <= 0.0)


class HexapodWalkingCTRNNCPG(CoupledCTRNN):
    """Alternating-tripod CPG gait with stance-foot locking and CTRNN modulation."""

    required_morphology_model = "morf-like-hexapod-outward-knee-v2"
    controller_version = "hexapod-tripod-ctrnn-cpg-v3"
    gait_groups = ((0, 2, 4), (1, 3, 5))
    neural_groups = gait_groups
    phase_offsets = np.array([0.0, np.pi, 0.0, np.pi, 0.0, np.pi])
    uses_internal_sensory_feedback = True

    def __init__(self) -> None:
        super().__init__(oscillator_frequency_hz=1.0)
        self.gait = HexapodWalkingCPG(
            leg_phase_offsets=self.phase_offsets,
            lock_stance_feet=True,
        )
        self.sensory_protocol = CONTACT_TERRAIN_SENSORY_PROTOCOL
        self.readout_bias.fill(0.0)
        self.readout_gain *= 0.25

    def reset(self) -> None:
        super().reset()
        self.gait.reset()

    def set_trainable_parameters(self, parameters: np.ndarray) -> None:
        super().set_trainable_parameters(parameters)
        self._sync_gait_frequency()

    def _sync_gait_frequency(self) -> None:
        self.gait.phi = self.frequency * self.gait.reference_period_s

    def step(self, observation: Observation, dt: float) -> np.ndarray:
        if self.sensory_protocol != CONTACT_TERRAIN_SENSORY_PROTOCOL:
            raise ValueError("walking CTRNN-CPG requires full contact-terrain feedback")
        self.gait.sensory_protocol = CONTACT_TERRAIN_PROTOCOL
        self._sync_gait_frequency()
        gait_target = self.gait.step(observation, dt)
        phase = np.arctan2(-self.gait.oscillator[1], self.gait.oscillator[0])
        phase_drive = np.sin(phase + self.phase_offsets)
        sensory_drive = (
            self.sensory_gain * self.sensory_weights @ observation.vector()
        )
        activity = (
            self.recurrent @ self.state
            + self.coupling * phase_drive
            + sensory_drive
        )
        self.state += dt * (
            -self.state + np.tanh(activity)
        ) / self.time_constant
        neural_output = self._readout()
        neural_residual = np.tanh(neural_output)
        for group in self.neural_groups:
            group_residual = np.mean(neural_residual[list(group)], axis=0)
            neural_residual[list(group)] = group_residual
        leg_phase = (
            phase + self.phase_offsets
        ) % (2.0 * np.pi)
        swing_progress = np.clip(
            (leg_phase - 2.0 * np.pi * self.gait.stance_duty_cycle)
            / (2.0 * np.pi * (1.0 - self.gait.stance_duty_cycle)),
            0.0,
            1.0,
        )
        swing_gate = np.sin(np.pi * swing_progress)
        target = gait_target + 0.25 * swing_gate[:, None] * neural_residual
        self.last_target = target
        return target.copy()
