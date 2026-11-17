from __future__ import annotations

import numpy as np

from .controllers import CONTACT_TERRAIN_PROTOCOL, Observation, REFERENCE_CPG_TIMING
from .hexapod_controller import (
    HexapodWalkingCPG, HexapodWalkingCTRNN, HexapodWalkingCTRNNCPG,
)


class _QuadrupedFootTargets:
    stance_anchor_weight = 0.2

    def _foot_targets(
        self, observation: Observation, dt: float,
        stride: np.ndarray, lifts: np.ndarray, stance: np.ndarray,
    ) -> np.ndarray:
        if observation.root_position is None or observation.root_rotation is None or observation.terrain_height_at is None:
            raise ValueError("quadruped walking requires pose and terrain height")
        terrain_height = observation.terrain_height_at
        root_rotation = observation.root_rotation[:2, :2]
        nominal_feet = np.column_stack((
            self.hips[:, 0],
            self.hips[:, 1] + 0.276 * np.sin(np.array([0.1, -0.1, 0.1, -0.1])),
            np.full(4, -0.02 - 0.276 * np.cos(0.1)),
        ))
        nominal_world = observation.root_position[:2] + nominal_feet @ observation.root_rotation[:2, :].T
        center_ground = float(np.median([terrain_height(point) for point in nominal_world]))
        target = np.zeros((6, 3))
        for leg, slot in enumerate((0, 3, 5, 2)):
            dx, lift = stride[slot], lifts[slot]
            if lift > 0.01 and observation.foot_contact[slot]:
                self.bump[leg] = min(0.015, self.bump[leg] + 0.05 * dt)
            elif lift < 0.003:
                self.bump[leg] = 0.0
            lift = max(0.0, float(lift)) + self.bump[leg]
            foot_world = nominal_world[leg] + root_rotation @ np.array([dx, 0.0])
            ground = terrain_height(foot_world)
            ahead = terrain_height(foot_world + root_rotation @ np.array([0.05, 0.0]))
            lift += max(0.0, ahead - ground) * min(1.0, lift / 0.035)
            down = 0.276 - (ground - center_ground) - lift
            abduction = 0.1 if leg in (0, 2) else -0.1
            if self.lock_stance_feet:
                if stance[slot] and observation.foot_contact[slot]:
                    if not self.stance_anchor_valid[leg]:
                        if (
                            observation.foot_position is None
                            or observation.foot_position.shape != (6, 3)
                        ):
                            raise ValueError("stance-foot locking requires measured foot positions")
                        self.stance_anchor_world[leg] = observation.foot_position[slot, :2]
                        self.stance_anchor_valid[leg] = True
                else:
                    self.stance_anchor_valid[leg] = False
                if self.stance_anchor_valid[leg]:
                    foot_world = self.stance_anchor_world[leg]
                    local_xy = root_rotation.T @ (foot_world - observation.root_position[:2])
                    dx += self.stance_anchor_weight * (
                        local_xy[0] - self.hips[leg, 0] - dx
                    )

            upper = 0.17
            lower = np.hypot(0.17, 0.025)
            distance = np.clip(np.hypot(dx, down), 0.01, upper + lower - 0.001)
            bend = np.arccos(np.clip(
                (distance**2 - upper**2 - lower**2) / (2.0 * upper * lower),
                -1.0, 1.0,
            ))
            hip_offset = np.arccos(np.clip(
                (upper**2 + distance**2 - lower**2) / (2.0 * upper * distance),
                -1.0, 1.0,
            ))
            direction = 1.0 if leg < 2 else -1.0
            knee = direction * bend + np.arctan2(0.025, 0.17)
            hip = np.arctan2(-dx, down) - direction * hip_offset
            target[slot] = (
                np.array([abduction, hip, knee])
                - np.array([0.0, 0.6, -1.2])
                + np.array([0.0, 1.65, -0.45])
            )
        self.last_target = target
        return target.copy()


class QuadrupedWalkingCPG(_QuadrupedFootTargets, HexapodWalkingCPG):
    """CPG-RBFN diagonal walking with terrain and foot-contact feedback."""

    required_morphology_model = "custom-quadruped-type-b-walking-v2"
    controller_version = "quadruped-diagonal-walking-v2"
    def __init__(self, *, lock_stance_feet: bool = False) -> None:
        super().__init__(lock_stance_feet=lock_stance_feet)
        self.phi *= 1.1
        theta = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
        states = np.column_stack((0.196 * np.cos(theta), -0.196 * np.sin(theta)))
        phase = theta / (2.0 * np.pi)
        duty = 0.7
        self.stance_duty_cycle = duty
        swing = np.clip((phase - duty) / (1.0 - duty), 0.0, 1.0)
        swing_stride = np.clip((swing - 0.2) / 0.6, 0.0, 1.0)
        swing_stride = swing_stride**2 * (3.0 - 2.0 * swing_stride)
        stride = np.where(
            phase < duty,
            0.03 * (1.0 - 2.0 * phase / duty),
            0.03 * (-1.0 + 2.0 * swing_stride),
        )
        lift = np.where(
            phase < duty, 0.0,
            0.035 * np.sin(np.pi * swing),
        )
        self.weights = np.linalg.lstsq(
            self._kernels(states), np.column_stack((stride, lift)), rcond=1e-5,
        )[0].T
        self.hips = np.array(
            [(0.15, 0.10), (0.15, -0.10), (-0.15, 0.10), (-0.15, -0.10)]
        )

    def step(self, observation: Observation, dt: float) -> np.ndarray:
        if dt <= 0 or not np.isfinite(dt):
            raise ValueError("dt must be positive and finite")
        if self.timing_protocol != REFERENCE_CPG_TIMING or self.sensory_protocol != CONTACT_TERRAIN_PROTOCOL:
            raise ValueError("quadruped walking requires reference timing and contact-terrain feedback")
        if observation.root_position is None or observation.root_rotation is None or observation.terrain_height_at is None:
            raise ValueError("quadruped walking requires pose and terrain height")

        self._timing_elapsed_s += dt
        updates = int((self._timing_elapsed_s + 1e-12) / self.reference_period_s)
        self._timing_elapsed_s -= updates * self.reference_period_s
        c, s = np.cos(self.phi), np.sin(self.phi)
        rotation = self.alpha * np.array([[c, s], [-s, c]])
        for _ in range(updates):
            self.oscillator = np.tanh(rotation @ self.oscillator)

        phase = np.arctan2(-self.oscillator[1], self.oscillator[0])
        stride = np.zeros(6)
        lifts = np.zeros(6)
        stance = np.zeros(6, dtype=bool)
        for leg, slot in enumerate((0, 3, 5, 2)):
            state = self.oscillator if leg in (0, 3) else -self.oscillator
            stride[slot], lifts[slot] = self.weights @ self._kernels(state)
            stance[slot] = (
                (phase + (0.0 if leg in (0, 3) else np.pi)) % (2.0 * np.pi)
                < 2.0 * np.pi * self.stance_duty_cycle
            )
        return self._foot_targets(observation, dt, stride, lifts, stance)


class QuadrupedWalkingCTRNN(_QuadrupedFootTargets, HexapodWalkingCTRNN):
    """Autonomous sensory CTRNN with an alternating-diagonal foot readout."""

    required_morphology_model = "custom-quadruped-type-b-walking-v2"
    controller_version = "quadruped-diagonal-ctrnn-v1"
    gait_groups = ((0, 3), (1, 2))
    apply_postural_reflex = False

    def __init__(self) -> None:
        super().__init__()
        self.hips = np.array(
            [(0.15, 0.10), (0.15, -0.10), (-0.15, 0.10), (-0.15, -0.10)]
        )
        self.readout_gain[:] = (0.03, 0.035, 0.0)

    def step(self, observation: Observation, dt: float) -> np.ndarray:
        difference = self._neural_differences(observation, dt)
        x = difference[0] / 0.42
        y = (difference[1] - difference[2]) / 0.72
        amplitude = min(1.0, float(np.hypot(x, y)))
        phase = (
            np.arctan2(-y, x) + self.readout_gain[2]
            + np.where(self.tripod_sign > 0, 0.0, np.pi)
        ) % (2.0 * np.pi) / (2.0 * np.pi)
        stance = phase < 0.7
        swing = np.clip((phase - 0.7) / 0.3, 0.0, 1.0)
        progress = np.clip((swing - 0.2) / 0.6, 0.0, 1.0)
        progress = progress**2 * (3.0 - 2.0 * progress)
        stride = np.clip(
            self.readout_bias[0] + amplitude * self.readout_gain[0] * np.where(
                stance, 1.0 - 2.0 * phase / 0.7, -1.0 + 2.0 * progress,
            ),
            -0.04, 0.04,
        )
        lift = np.where(stance, 0.0, np.clip(
            self.readout_bias[1] + amplitude * (
                self.readout_gain[1] + self.readout_bias[2] * np.abs(difference[0])
            ) * np.sin(np.pi * swing),
            0.0, 0.05,
        ))
        return self._foot_targets(observation, dt, stride, lift, stance)


class QuadrupedWalkingCTRNNCPG(HexapodWalkingCTRNNCPG):
    """Diagonal-pair quadruped gait with sensory CTRNN modulation."""

    required_morphology_model = "custom-quadruped-type-b-walking-v2"
    controller_version = "quadruped-diagonal-ctrnn-cpg-v1"
    gait_groups = ((0, 3), (1, 2))
    neural_groups = ((0, 2), (3, 5))
    phase_offsets = np.array([0.0, 0.0, 0.0, np.pi, 0.0, np.pi])
    apply_postural_reflex = False

    def __init__(self) -> None:
        super().__init__()
        self.gait = QuadrupedWalkingCPG(lock_stance_feet=True)
        self.frequency = 2.0 * np.pi * 1.1
